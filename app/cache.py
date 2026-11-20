"""进程级路网缓存:有界 LRU,路网索引与最短路表共享同一额度。

额度按"项"计量:
- 每个驻留(已缓存)路网索引按其路段数计项(每条已缓存路段占一项);
- 每张已缓存的最短路表按其中可达节点数计项(每个可达节点占一项)。

语义:
- 额度足够时,同版本的重复匹配复用同一份不可变索引与已缓存的最短路表;
- 装不进额度的索引或最短路表只作为当次分析的临时数据,请求结束即释放,
  不进入共享缓存;
- 淘汰某个路网索引时一并清除它的全部最短路表;仍在使用该索引的请求持有
  自己的临时表副本,且不能再把表写回共享缓存;
- Dijkstra 计算在锁外进行,缓存锁只保护账本与字典,因此某个版本计算最短
  路时,其他版本的匹配可以继续进行。
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from .matcher import NetworkIndex, dijkstra

DEFAULT_CACHE_ITEM_LIMIT = 20000


def parse_item_limit(raw: str | None) -> int:
    """解析缓存额度环境变量;缺省返回默认值,非法值抛 ValueError。"""
    if raw is None or raw.strip() == "":
        return DEFAULT_CACHE_ITEM_LIMIT
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"CACHE_ITEM_LIMIT 必须是非负整数,收到: {raw!r}") from exc
    if value < 0:
        raise ValueError(f"CACHE_ITEM_LIMIT 必须是非负整数,收到: {raw!r}")
    return value


class CacheEntry:
    """单个路网版本在共享缓存中的登记项。"""

    def __init__(self, key: tuple[str, int]):
        self.key = key
        self.index: NetworkIndex | None = None
        self.resident = False
        # 共享最短路表:src -> (dist, prev),仅在 resident 时允许写入
        self.tables: dict = {}

    @property
    def index_cost(self) -> int:
        """索引驻留成本:每条路段一项。"""
        return len(self.index.segments) if self.index is not None else 0

    @property
    def table_cost(self) -> int:
        """最短路表驻留成本:每张表中每个可达节点一项。"""
        return sum(len(dist) for dist, _ in self.tables.values())


class CacheHandle:
    """一次匹配请求持有的句柄;close() 后释放请求级临时数据。"""

    def __init__(self, cache: "NetworkCache", entry: CacheEntry):
        self._cache = cache
        self.entry = entry
        # 当次分析的临时最短路表(含装不进共享额度的表);请求结束随句柄释放
        self._local: dict = {}
        # active_handles 的递增在 NetworkCache._make_handle 的持锁区间内完成

    @property
    def index(self) -> NetworkIndex:
        return self.entry.index

    def shortest_from(self, src: tuple[float, float]):
        """有向图最短路:共享缓存命中 -> 本请求临时表 -> 现场 Dijkstra。"""
        # 1) 共享缓存(仅短暂持锁)
        cached = self._cache.lookup_table(self.entry, src)
        if cached is not None:
            return cached
        # 2) 本请求已经算过的临时表
        cached = self._local.get(src)
        if cached is not None:
            return cached
        # 3) 锁外计算 Dijkstra:不阻塞其他版本的匹配
        table = dijkstra(self.entry.index.adj, src)
        self._local[src] = table
        # 尝试发布到共享缓存;索引已被淘汰或额度不足时静默保留为临时数据
        self._cache.publish_table(self.entry, src, table)
        return table

    def close(self) -> None:
        self._cache.release_handle()
        self._local.clear()


@dataclass
class _Building:
    entry: CacheEntry
    event: threading.Event = field(default_factory=threading.Event)


class NetworkCache:
    """路网索引 + 最短路表的进程级有界 LRU 缓存。"""

    def __init__(self, item_limit: int = DEFAULT_CACHE_ITEM_LIMIT):
        if item_limit < 0:
            raise ValueError("缓存额度不能为负数")
        self.item_limit = item_limit
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int], CacheEntry] = OrderedDict()
        # 未完成首次构建的版本,供并发请求等待同一次构建
        self._building: dict[tuple[str, int], _Building] = {}
        self.active_handles = 0
        self.evictions = 0

    def is_known(self, key: tuple[str, int]) -> bool:
        """该版本是否已有驻留索引或正在构建(用于避免无谓的整表读取)。"""
        with self._lock:
            return key in self._entries or key in self._building

    def lookup_table(self, entry: CacheEntry, src):
        """命中共享最短路表则返回表并刷新 LRU 顺序;否则返回 None。"""
        with self._lock:
            if entry.resident:
                cached = entry.tables.get(src)
                if cached is not None:
                    self._entries.move_to_end(entry.key)
                    return cached
        return None

    def release_handle(self) -> None:
        with self._lock:
            self.active_handles = max(0, self.active_handles - 1)

    # ------------------------------------------------------------- 取索引
    def acquire(
        self,
        key: tuple[str, int],
        builder: Callable[[], NetworkIndex],
    ) -> CacheHandle:
        """获取某版本的句柄;未命中时调用 builder 构建(在锁外执行)。"""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return self._make_handle(entry)  # 句柄登记在同一次持锁内完成
            pending = self._building.get(key)
        if pending is not None:
            # 另一个请求正在构建同一版本:等待并复用其产物(即便它因超额未驻留)
            pending.event.wait()
            with self._lock:
                entry = self._entries.get(key) or pending.entry
                return self._make_handle(entry)

        entry = CacheEntry(key)
        pending = _Building(entry)
        with self._lock:
            self._building[key] = pending
        try:
            # builder 读取 SQLite 并构建索引,耗时操作放在锁外
            index = builder()
            entry.index = index
            with self._lock:
                if self._make_room_locked(len(index.segments), exclude_key=None):
                    entry.resident = True
                    self._entries[key] = entry
                    self._entries.move_to_end(key)
                # 额度装不下:entry 不进入共享缓存,仅作为本次并发组的临时对象
                return self._make_handle(entry)
        finally:
            pending.event.set()
            with self._lock:
                self._building.pop(key, None)

    def _make_handle(self, entry: CacheEntry) -> CacheHandle:
        """登记一个请求句柄;调用方必须已持有 self._lock。"""
        self.active_handles += 1
        return CacheHandle(self, entry)

    # ----------------------------------------------------------- 发布表
    def publish_table(self, entry: CacheEntry, src, table) -> bool:
        """把最短路表发布到共享缓存。返回是否成功驻留。"""
        cost = len(table[0])  # 可达节点数
        with self._lock:
            if not entry.resident:
                # 索引已被淘汰(或从未驻留):不能把表写回共享缓存
                return False
            if src in entry.tables:
                return True
            if not self._make_room_locked(cost, exclude_key=entry.key):
                return False
            entry.tables[src] = table
            self._entries.move_to_end(entry.key)
            return True

    # ------------------------------------------------------------- 淘汰
    def _make_room_locked(self, need: int, exclude_key) -> bool:
        """尝试腾出 need 项空间;单条数据自身超过总额度时返回 False。

        exclude_key 对应的登记项不会被淘汰(用于发布表时保护当前版本)。
        """
        if need > self.item_limit:
            return False
        for key in list(self._entries.keys()):
            if self._used_locked() + need <= self.item_limit:
                return True
            if key == exclude_key:
                continue
            self._evict_locked(key)
        return self._used_locked() + need <= self.item_limit

    def _evict_locked(self, key: tuple[str, int]) -> None:
        entry = self._entries.pop(key)
        entry.resident = False
        entry.tables.clear()  # 淘汰索引时一并清除它的最短路表
        self.evictions += 1

    def _used_locked(self) -> int:
        return sum(e.index_cost + e.table_cost for e in self._entries.values())

    # ------------------------------------------------------------- 观测
    def stats(self) -> dict:
        """缓存账本快照(供测试与运维排查)。"""
        with self._lock:
            return {
                "quota": self.item_limit,
                "used": self._used_locked(),
                "active_handles": self.active_handles,
                "evictions": self.evictions,
                "entries": [
                    {
                        "key": list(key),
                        "resident": e.resident,
                        "segments": e.index_cost,
                        "sp_tables": len(e.tables),
                        "sp_nodes": e.table_cost,
                    }
                    for key, e in self._entries.items()
                ],
            }


_singleton: NetworkCache | None = None
_singleton_lock = threading.Lock()


def get_cache() -> NetworkCache:
    """进程内唯一的共享缓存(额度由 CACHE_ITEM_LIMIT 配置)。"""
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = NetworkCache(parse_item_limit(os.environ.get("CACHE_ITEM_LIMIT")))
    return _singleton
