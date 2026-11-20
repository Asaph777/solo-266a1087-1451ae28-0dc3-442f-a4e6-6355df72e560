"""进程缓存语义测试:共享额度、LRU 淘汰、临时数据、并发与版本隔离。"""
from __future__ import annotations

import threading

import pytest

from app.cache import (
    DEFAULT_CACHE_ITEM_LIMIT,
    NetworkCache,
    parse_item_limit,
)
from app.matcher import NetworkIndex, Segment, TrackPoint

# 一条由 n 个首尾相连路段串成的有向链:N0 -> N1 -> ... -> Nn,每段 100m
def chain_segments(n: int, prefix: str = "S") -> list[Segment]:
    segs = []
    for i in range(n):
        segs.append(Segment(f"{prefix}{i}", 39.900, 116.400 + i * 0.001,
                            39.900, 116.400 + (i + 1) * 0.001, 100.0))
    return segs


def chain_index(n: int, prefix: str = "S") -> NetworkIndex:
    return NetworkIndex(chain_segments(n, prefix))


# 沿整条链的轨迹:每段中部一个点,保证匹配会触发起始节点的最短路计算
def chain_points(n: int) -> list[TrackPoint]:
    from datetime import datetime, timedelta, timezone

    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [
        TrackPoint(t0 + timedelta(seconds=10 * k), 39.900, 116.400 + (k + 0.5) * 0.001)
        for k in range(n)
    ]


def key_of(v: int) -> tuple[str, int]:
    return ("/tmp/test.db", v)


# ------------------------------------------------------------------ 配置
def test_parse_item_limit():
    assert parse_item_limit(None) == DEFAULT_CACHE_ITEM_LIMIT
    assert parse_item_limit("") == DEFAULT_CACHE_ITEM_LIMIT
    assert parse_item_limit("0") == 0
    assert parse_item_limit("12345") == 12345
    with pytest.raises(ValueError):
        parse_item_limit("-1")
    with pytest.raises(ValueError):
        parse_item_limit("abc")


# ----------------------------------------------------------- 额度与复用
def test_reuse_index_and_sp_tables_within_quota():
    cache = NetworkCache(item_limit=10_000)
    build_calls = []

    def builder():
        build_calls.append(1)
        return chain_index(10)

    h1 = cache.acquire(key_of(1), builder)
    h1.index.match(chain_points(10), sp_lookup=h1.shortest_from)
    h1.close()

    stats = cache.stats()
    assert stats["used"] > 0
    used_after_first = stats["used"]

    # 同版本重复匹配:不重新构建索引,复用最短路表
    h2 = cache.acquire(key_of(1), builder)
    h2.index.match(chain_points(10), sp_lookup=h2.shortest_from)
    h2.close()
    assert sum(build_calls) == 1
    assert cache.stats()["used"] == used_after_first
    assert cache.stats()["evictions"] == 0


def test_item_accounting_segments_and_reachable_nodes():
    cache = NetworkCache(item_limit=10_000)
    h = cache.acquire(key_of(1), lambda: chain_index(10))
    idx = h.index
    # 源点取链首节点,Dijkstra 可达全部 11 个节点
    src = chain_segments(10)[0].start_node
    table = h.shortest_from(src)
    h.close()

    entry = cache.stats()["entries"][0]
    assert entry["segments"] == 10
    assert entry["sp_nodes"] == len(table[0]) == 11
    assert cache.stats()["used"] == 10 + 11


# ----------------------------------------------------------- LRU 淘汰
def test_eviction_drops_index_and_its_sp_tables():
    # 额度只够同时驻留两个 10 路段的索引(匹配产生的最短路表装不进时仅作临时数据)
    cache = NetworkCache(item_limit=20)

    def acquire_version(v: int):
        h = cache.acquire(key_of(v), lambda v=v: chain_index(10, prefix=f"V{v}"))
        # 触发最短路计算;无空余额度时表仅作当次临时数据,不额外占用共享额度
        h.index.match(chain_points(3), sp_lookup=h.shortest_from)
        return h

    h1 = acquire_version(1)
    h2 = acquire_version(2)
    # 驻留项始终不超过额度;v1 作为最旧项可能已被 v2 挤出
    assert all(e["segments"] + e["sp_nodes"] <= 20 for e in cache.stats()["entries"])
    assert cache.stats()["used"] <= cache.item_limit

    # 第三个版本触发淘汰:最久未用的 v1 一定不在缓存中
    h3 = acquire_version(3)
    keys = {tuple(e["key"]) for e in cache.stats()["entries"]}
    assert key_of(1) not in keys
    assert key_of(3) in keys
    assert cache.stats()["evictions"] >= 1
    assert cache.stats()["used"] <= cache.item_limit

    # v1 仍在使用中的句柄可以继续分析(临时表),且不能把表写回共享缓存
    assert h1.entry.resident is False
    published = cache.publish_table(h1.entry, ("x", 0.0), ({("x", 0.0): 0.0}, {}))
    assert published is False
    h1.index.match(chain_points(5), sp_lookup=h1.shortest_from)  # 不报错即可
    h1.close(); h2.close(); h3.close()
    # 所有请求结束后,临时表不残留,共享缓存仍不超额
    assert cache.stats()["used"] <= cache.item_limit


def test_lru_order_refresh_on_reuse():
    cache = NetworkCache(item_limit=30)  # 先容纳三个 10 路段的索引
    for v in range(1, 4):
        h = cache.acquire(key_of(v), lambda v=v: chain_index(10, prefix=f"V{v}"))
        h.close()
    # 复用 v1 使其变为最近使用,LRU 顺序变为 v2(最旧) < v3 < v1(最新)
    h1 = cache.acquire(key_of(1), lambda: chain_index(10, prefix="V1"))
    h1.close()
    # 第四个版本需腾出空间:应淘汰最久未用的 v2,而不是 v1
    h4 = cache.acquire(key_of(4), lambda: chain_index(10, prefix="V4"))
    h4.close()
    keys = {tuple(e["key"]) for e in cache.stats()["entries"]}
    assert key_of(1) in keys
    assert key_of(2) not in keys
    assert {key_of(3), key_of(4)} <= keys


# ----------------------------------------------------- 超额数据的临时性
def test_oversized_index_is_never_cached():
    cache = NetworkCache(item_limit=5)  # 10 路段的索引自身就超额
    h = cache.acquire(key_of(1), lambda: chain_index(10))
    assert h.entry.resident is False
    assert cache.stats()["entries"] == []
    h.index.match(chain_points(5), sp_lookup=h.shortest_from)  # 临时表可用
    h.close()
    assert cache.stats()["used"] == 0  # 请求结束不残留任何共享缓存项


def test_oversized_sp_table_stays_transient():
    cache = NetworkCache(item_limit=10)  # 索引占满额度,任何最短路表都超额
    h = cache.acquire(key_of(1), lambda: chain_index(10))
    src = chain_segments(10)[0].start_node
    t1 = h.shortest_from(src)
    t2 = h.shortest_from(src)  # 同请求内临时表复用
    assert t1 is t2
    assert cache.stats()["entries"][0]["sp_tables"] == 0
    h.close()
    # 新请求拿不到上一请求的临时表,需重新计算
    h2 = cache.acquire(key_of(1), lambda: chain_index(10))
    assert h2._local == {}
    h2.close()


# ----------------------------------------------------------- 并发语义
def test_other_versions_keep_going_while_dijkstra_runs():
    cache = NetworkCache(item_limit=10_000)
    for v in range(1, 4):
        h = cache.acquire(key_of(v), lambda v=v: chain_index(10, prefix=f"V{v}"))
        h.close()

    progress = []

    def slow_lookup_factory(handle):
        def lookup(src):
            progress.append(("start", handle.entry.key))
            barrier.wait(5)
            progress.append(("done", handle.entry.key))
            return handle.shortest_from(src)
        return lookup

    barrier = threading.Event()
    h_big = cache.acquire(key_of(99), lambda: chain_index(10, prefix="B"))
    t = threading.Thread(
        target=lambda: h_big.index.match(chain_points(4), sp_lookup=slow_lookup_factory(h_big))
    )
    t.start()
    # 等慢版本进入 Dijkstra(此时它不持有任何缓存锁)
    deadline = 0
    while not progress and deadline < 500:
        threading.Event().wait(0.01)
        deadline += 1
    assert progress and progress[0][0] == "start"

    # 慢版本阻塞期间,其他版本仍能完成匹配(缓存锁不被 Dijkstra 持有)
    h_other = cache.acquire(key_of(1), lambda: chain_index(10, prefix="V1"))
    res = h_other.index.match(chain_points(4), sp_lookup=h_other.shortest_from)
    assert res["total_points"] == 4
    h_other.close()

    barrier.set()
    t.join(5)
    h_big.close()
    assert not t.is_alive()


def test_concurrent_acquire_same_version_builds_once():
    cache = NetworkCache(item_limit=10_000)
    build_count = 0
    entered = threading.Event()
    release = threading.Event()

    def builder():
        nonlocal build_count
        build_count += 1
        entered.set()
        release.wait(5)
        return chain_index(10)

    handles: list = []

    def worker():
        handles.append(cache.acquire(key_of(1), builder))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for th in threads:
        th.start()
    assert entered.wait(5)
    release.set()
    for th in threads:
        th.join(5)
    assert build_count == 1
    assert len({h.entry for h in handles}) == 1
    for h in handles:
        h.close()
