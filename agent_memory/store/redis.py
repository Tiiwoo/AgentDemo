"""基于 Redis 的长期记忆 Store 实现。

使用 Redis Hash 存储 KV 记录，Redis Set 维护 namespace 索引，
支持可选的 EmbeddingBackend 注入语义检索能力。

数据结构：
- 记录 Hash:   store:item:{ns_str}:{key}
  字段: value (JSON 字符串), created_at (ISO), updated_at (ISO)
- Namespace 键集合: store:ns:{ns_str}  → Redis Set，存该 namespace 下所有 key
- 全局 namespace 集合: store:namespaces → Redis Set，存所有 ns_str
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

import redis

from agent_memory.store.base import BaseCustomStore, StoreItem
from agent_memory.store.embedding import EmbeddingBackend

_ITEM_PREFIX = "store:item:"
_NS_PREFIX = "store:ns:"
_NS_SET = "store:namespaces"


class RedisStore(BaseCustomStore):
    """基于 Redis 的分布式长期记忆 Store。

    使用连接池管理连接，value 以 JSON 字符串存储在 Hash 中，
    支持通过 EmbeddingBackend 注入语义检索能力。
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        max_connections: int = 20,
        embedding_backend: EmbeddingBackend | None = None,
        *,
        embed_key: str = "text",
        sync_index: bool = True,
        ttl_seconds: int | None = None,
    ) -> None:
        super().__init__(embedding_backend=embedding_backend)
        self._redis_url = redis_url
        self._max_connections = max_connections
        self._embed_key = embed_key
        self._sync_index = sync_index
        self._ttl_seconds = ttl_seconds
        self._pool: Optional[redis.ConnectionPool] = None
        self._redis: Optional[redis.Redis] = None

    # ── 内部工具 ──

    @staticmethod
    def _ns_to_str(namespace: tuple[str, ...]) -> str:
        return ".".join(namespace)

    @staticmethod
    def _str_to_ns(ns_str: str) -> tuple[str, ...]:
        return tuple(ns_str.split("."))

    def _item_key(self, ns_str: str, key: str) -> str:
        return f"{_ITEM_PREFIX}{ns_str}:{key}"

    def _ns_set_key(self, ns_str: str) -> str:
        return f"{_NS_PREFIX}{ns_str}"

    def _row_to_item(self, ns_str: str, key: str, data: dict) -> StoreItem:
        # decode_responses=False 保证所有字段均为 bytes
        return StoreItem(
            namespace=self._str_to_ns(ns_str),
            key=key,
            value=json.loads(data[b"value"]),
            created_at=datetime.fromisoformat(data[b"created_at"].decode()),
            updated_at=datetime.fromisoformat(data[b"updated_at"].decode()),
        )

    # ── 生命周期 ──

    def setup(self) -> None:
        self._pool = redis.ConnectionPool.from_url(
            self._redis_url,
            max_connections=self._max_connections,
            decode_responses=False,
        )
        self._redis = redis.Redis(connection_pool=self._pool)
        if self.embedding_backend is not None:
            self.embedding_backend.setup()

    def ping(self) -> bool:
        try:
            return bool(self._redis.ping())
        except Exception:
            return False

    def close(self) -> None:
        if self._pool is not None:
            self._pool.disconnect()
            self._pool = None
            self._redis = None
        if self.embedding_backend is not None:
            self.embedding_backend.close()

    # ── KV 基础操作 ──

    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict,
        *,
        index: Any = None,
        ttl: float | None = None,
    ) -> None:
        ns_str = self._ns_to_str(namespace)
        item_key = self._item_key(ns_str, key)
        now = datetime.now(timezone.utc).isoformat()

        pipe = self._redis.pipeline()
        # 保留原始 created_at（如果已存在）
        existing = self._redis.hget(item_key, b"created_at")
        created_at = existing.decode() if existing else now

        pipe.hset(
            item_key,
            mapping={
                b"value": json.dumps(value, ensure_ascii=False).encode(),
                b"created_at": created_at.encode(),
                b"updated_at": now.encode(),
            },
        )
        effective_ttl = int(ttl) if ttl is not None else self._ttl_seconds
        if effective_ttl is not None:
            pipe.expire(item_key, effective_ttl)

        # 维护 namespace 索引
        pipe.sadd(self._ns_set_key(ns_str), key.encode())
        pipe.sadd(_NS_SET, ns_str.encode())
        pipe.execute()

        if self.embedding_backend is not None and self._sync_index:
            text = value.get(self._embed_key)
            if text is not None:
                embedding = self.embedding_backend.embed([text])[0]
                self.embedding_backend.index(ns_str, key, embedding)

    def get(
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool = True,
    ) -> StoreItem | None:
        ns_str = self._ns_to_str(namespace)
        item_key = self._item_key(ns_str, key)
        data = self._redis.hgetall(item_key)
        if not data:
            return None
        if refresh_ttl and self._ttl_seconds is not None:
            self._redis.expire(item_key, self._ttl_seconds)
        return self._row_to_item(ns_str, key, data)

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        ns_str = self._ns_to_str(namespace)
        pipe = self._redis.pipeline()
        pipe.delete(self._item_key(ns_str, key))
        pipe.srem(self._ns_set_key(ns_str), key.encode())
        pipe.execute()

        # 若 namespace 已空，从全局集合移除
        if self._redis.scard(self._ns_set_key(ns_str)) == 0:
            self._redis.srem(_NS_SET, ns_str.encode())

        if self.embedding_backend is not None:
            self.embedding_backend.remove(ns_str, key)

    def list_keys(
        self,
        namespace: tuple[str, ...],
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoreItem]:
        ns_str = self._ns_to_str(namespace)
        raw_keys = self._redis.smembers(self._ns_set_key(ns_str))
        keys = sorted(k.decode() for k in raw_keys)
        page = keys[offset: offset + limit]

        items: list[StoreItem] = []
        for key in page:
            item = self.get(namespace, key, refresh_ttl=False)
            if item is not None:
                items.append(item)
        return items

    def list_namespaces(
        self,
        prefix: tuple[str, ...] = (),
        *,
        match_conditions: tuple[Any, ...] | None = None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]:
        raw = self._redis.smembers(_NS_SET)
        namespaces = [self._str_to_ns(ns.decode()) for ns in raw]

        if prefix:
            namespaces = [ns for ns in namespaces if ns[:len(prefix)] == prefix]

        namespaces = self._filter_namespaces(
            namespaces,
            match_conditions=match_conditions,
            max_depth=max_depth,
        )
        return namespaces[offset: offset + limit]

    @staticmethod
    def _filter_namespaces(
        namespaces: list[tuple[str, ...]],
        *,
        match_conditions: tuple[Any, ...] | None,
        max_depth: int | None,
    ) -> list[tuple[str, ...]]:
        filtered: list[tuple[str, ...]] = []
        for ns in namespaces:
            if max_depth is not None and len(ns) > max_depth:
                continue
            if match_conditions and not all(
                RedisStore._match_namespace(ns, c) for c in match_conditions
            ):
                continue
            filtered.append(ns)
        return sorted(filtered)

    @staticmethod
    def _match_namespace(namespace: tuple[str, ...], condition: Any) -> bool:
        path = tuple(getattr(condition, "path", ()))
        match_type = getattr(condition, "match_type", "prefix")
        if match_type == "prefix":
            return namespace[:len(path)] == path
        if match_type == "suffix":
            return namespace[-len(path):] == path if path else True
        return False

    # ── 降级搜索 ──

    def _fallback_search(
        self,
        namespace: tuple[str, ...],
        query: str | None,
        *,
        limit: int,
        offset: int,
        filter: dict[str, Any] | None,
    ) -> list[StoreItem]:
        """无 embedding_backend 时的降级搜索：全量加载后做内存过滤。"""
        items = self.list_keys(namespace, limit=10000, offset=0)
        if query:
            q = query.lower()
            items = [it for it in items if q in json.dumps(it.value, ensure_ascii=False).lower()]
        if filter:
            items = [
                it for it in items
                if all(it.value.get(k) == v for k, v in filter.items())
            ]
        items.sort(key=lambda it: it.updated_at, reverse=True)
        return items[offset: offset + limit]
