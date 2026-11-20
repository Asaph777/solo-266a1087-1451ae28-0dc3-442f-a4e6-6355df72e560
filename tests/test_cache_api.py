"""端到端缓存行为:多版本轮询匹配下的有界内存与同版本复用。

复现问题场景:同一条 80 点轨迹,依次用多个 2000 路段的路网版本匹配,
256 MiB 地址空间下旧实现因索引/最短路表无界缓存而失败。
"""
from __future__ import annotations

import os
import resource
import tempfile

os.environ["DATABASE_PATH"] = os.path.join(tempfile.mkdtemp(prefix="trajcache_"), "test.db")
# 远小于全部版本总路段数的额度:强制 LRU 淘汰
os.environ["CACHE_ITEM_LIMIT"] = "6000"

from fastapi.testclient import TestClient

from app import db
from app.cache import get_cache
from app.main import app

db.init_db()
client = TestClient(app)


def make_chain_network(version: str, n: int = 2000):
    """2000 条首尾相连的有向路段,沿经度方向延伸。"""
    return {
        "version": version,
        "segments": [
            {"segment_id": f"{version}-S{i}",
             "start_lat": 39.900, "start_lon": 116.400 + i * 0.0008,
             "end_lat": 39.900, "end_lon": 116.400 + (i + 1) * 0.0008,
             "length_m": 70.0}
            for i in range(n)
        ],
    }


def make_trajectory_along_chain(points: int = 80):
    """轨迹点沿链的前若干路段中部行进,每个版本都能匹配成功。"""
    return {
        "name": "cycle",
        "points": [
            {"timestamp": f"2026-01-01T08:00:{k:02d}Z" if k < 60
             else f"2026-01-01T08:01:{k - 60:02d}Z",
             "lat": 39.900, "lon": 116.400 + (k + 0.5) * 0.0008}
            for k in range(points)
        ],
    }


def test_many_versions_cycle_within_quota_and_reuse():
    cache = get_cache()
    assert cache.item_limit == 6000

    traj = client.post("/api/trajectories", json=make_trajectory_along_chain()).json()
    tid = traj["trajectory_id"]
    assert traj["point_count"] == 80

    versions = [f"net-{i}" for i in range(6)]
    for v in versions:
        r = client.post("/api/networks", json=make_chain_network(v))
        assert r.status_code == 201, r.text

    # 第一轮:依次用每个版本匹配(每版本索引 2000 项,额度只够驻留约 3 个)
    first_distance = {}
    for v in versions:
        r = client.post("/api/match", json={"trajectory_id": tid, "network_version": v})
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["matched_points"] == 80
        assert body["gaps"] == []
        assert len(body["path"]) >= 1
        first_distance[v] = body["total_distance_m"]

    stats = cache.stats()
    assert stats["used"] <= stats["quota"]
    assert stats["evictions"] > 0  # 确实发生了淘汰而非无界增长

    # 第二轮:每个版本再次匹配仍成功,且结果与第一轮完全一致(原规则不变)
    for v in versions:
        res = client.post("/api/match",
                          json={"trajectory_id": tid, "network_version": v}).json()
        assert res["matched_points"] == 80
        assert res["gaps"] == []
        assert res["total_distance_m"] == first_distance[v]
        assert [p["segment_id"] for p in res["path"]][0] == f"{v}-S0"

    # 轮询结束后缓存仍然有界
    assert cache.stats()["used"] <= cache.stats()["quota"]

    # 历史分析全部可查(按版本过滤,每版本两轮)
    for v in versions:
        rows = client.get("/api/analyses", params={"network_version": v}).json()["analyses"]
        assert len(rows) == 2
        assert all(a["network_version"] == v for a in rows)


def test_repeated_same_version_reuses_cached_index():
    cache = get_cache()
    v = "net-reuse"
    r = client.post("/api/networks", json=make_chain_network(v, n=100))
    assert r.status_code == 201, r.text
    nid = r.json()["network_id"]
    traj = client.post("/api/trajectories", json=make_trajectory_along_chain(20)).json()

    for _ in range(3):
        res = client.post("/api/match",
                          json={"trajectory_id": traj["trajectory_id"],
                                "network_version": v}).json()
        assert res["gaps"] == []
        assert res["matched_points"] == 20

    # 同一版本在共享缓存中只驻留一份索引
    from app import db as _db
    nid_key = (_db.db_path(), nid)
    entries = [e for e in cache.stats()["entries"] if tuple(e["key"]) == nid_key]
    assert len(entries) == 1
    assert cache.stats()["used"] <= cache.stats()["quota"]


def test_memory_does_not_grow_unbounded_across_versions():
    """轮询大量版本后,共享缓存始终不超额;峰值 RSS 不随版本数线性膨胀。"""
    traj = client.post("/api/trajectories", json=make_trajectory_along_chain(40)).json()
    for i in range(3):
        client.post("/api/networks", json=make_chain_network(f"mem-{i}"))
        r = client.post("/api/match",
                        json={"trajectory_id": traj["trajectory_id"],
                              "network_version": f"mem-{i}"})
        assert r.status_code == 201, r.text
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    for i in range(3, 10):
        client.post("/api/networks", json=make_chain_network(f"mem-{i}"))
        r = client.post("/api/match",
                        json={"trajectory_id": traj["trajectory_id"],
                              "network_version": f"mem-{i}"})
        assert r.status_code == 201, r.text

    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert get_cache().stats()["used"] <= get_cache().stats()["quota"]
    # 7 个额外的 2000 路段版本若全部驻留会显著抬高 RSS;有界缓存下放宽到 200 MiB
    assert after < baseline + 200_000  # 单位 KiB
