"""PostgreSQL 后端的长期记忆 Store 实现。

使用 psycopg2 连接池，将 StoreItem 持久化到 PostgreSQL，
value 字段以 JSONB 存储，支持可选的 embedding 语义检索。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

from agent_memory.store.base import BaseCustomStore, StoreItem
from agent_memory.store.embedding import EmbeddingBackend

# ── 建表 DDL ──

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS store_items (
    namespace_path TEXT NOT NULL,
    key            TEXT NOT NULL,
    value          JSONB NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace_path, key)
);
"""

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_store_ns ON store_items (namespace_path);
"""


class PostgresStore(BaseCustomStore):
    """基于 PostgreSQL 的分布式长期记忆 Store。

    使用 ThreadedConnectionPool 管理连接，value 以 JSONB 格式存储，
    支持通过 EmbeddingBackend 注入语义检索能力。
    """

    def __init__(
        self,
        dsn: str,
        pool_min: int = 2,
        pool_max: int = 20,
        embedding_backend: EmbeddingBackend | None = None,
        *,
        embed_key: str = "text",
        sync_index: bool = True,
    ) -> None:
        """初始化 PostgresStore。

        Args:
            dsn: PostgreSQL 连接字符串。
            pool_min: 连接池最小连接数。
            pool_max: 连接池最大连接数。
            embedding_backend: 可选的向量检索后端。
            embed_key: value dict 中用于 embedding 的字段名，默认 "text"。
                约定俗成：所有需要语义搜索的记录把待索引文本放到这个字段。
            sync_index: 是否在 put() 中同步索引向量。默认 True（写入即可搜）。
                生产 best practice：若 embedding 服务延迟敏感，可置为 False，
                改由后台任务异步消费 KV 表索引（事实写入不被 embed 阻塞）。

        Best practice：连接池在 setup() 创建而非 __init__，便于单元测试和延迟初始化。
        """
        super().__init__(embedding_backend=embedding_backend)
        self._dsn = dsn
        self._pool_min = pool_min
        self._pool_max = pool_max
        self._embed_key = embed_key
        self._sync_index = sync_index
        self._pool: ThreadedConnectionPool | None = None

    # ── 内部工具方法 ──

    @staticmethod
    def _ns_to_str(namespace: tuple[str, ...]) -> str:
        """将 namespace 元组拼接为 '.' 分隔的字符串。"""
        return ".".join(namespace)

    @staticmethod
    def _str_to_ns(namespace_path: str) -> tuple[str, ...]:
        """将 '.' 分隔的字符串还原为 namespace 元组。"""
        return tuple(namespace_path.split("."))

    def _getconn(self) -> Any:
        """从连接池获取一个连接。"""
        if self._pool is None:
            raise RuntimeError("Store 尚未初始化，请先调用 setup()")
        return self._pool.getconn()

    def _putconn(self, conn: Any) -> None:
        """将连接归还到连接池，归还前清理事务状态。"""
        if self._pool is not None:
            close = False
            try:
                conn.rollback()
            except Exception:
                close = True
            self._pool.putconn(conn, close=close)

    @staticmethod
    def _row_to_item(row: tuple) -> StoreItem:
        """将数据库行转换为 StoreItem。

        行格式: (namespace_path, key, value, created_at, updated_at)
        """
        namespace_path, key, value, created_at, updated_at = row
        # value 可能已经被 psycopg2 自动反序列化为 dict，
        # 也可能是 JSON 字符串，需要兼容处理
        if isinstance(value, str):
            value = json.loads(value)
        return StoreItem(
            namespace=PostgresStore._str_to_ns(namespace_path),
            key=key,
            value=value,
            created_at=created_at,
            updated_at=updated_at,
        )

    # ── 生命周期 ──

    def setup(self) -> None:
        """初始化连接池并创建数据表。

        如果存在 embedding_backend，也会调用其 setup()。
        """
        self._pool = ThreadedConnectionPool(
            self._pool_min,
            self._pool_max,
            self._dsn,
        )
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_CREATE_TABLE_SQL)
                cur.execute(_CREATE_INDEX_SQL)
            conn.commit()
        finally:
            self._putconn(conn)

        if self.embedding_backend is not None:
            self.embedding_backend.setup()

    def ping(self) -> bool:
        """健康检查：执行 SELECT 1 验证连接可用。"""
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
        except Exception:
            return False
        finally:
            self._putconn(conn)

    def close(self) -> None:
        """关闭连接池，释放所有数据库连接。

        如果存在 embedding_backend，也会调用其 close()。
        """
        if self._pool is not None:
            self._pool.closeall()
            self._pool = None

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
        """写入或更新一条记录。

        使用 UPSERT 语义：存在则更新 value 和 updated_at，不存在则插入。
        如果配置了 embedding_backend 且 value 中包含 embed_key 对应的文本，
        会同步索引向量。
        """
        ns_str = self._ns_to_str(namespace)
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO store_items (namespace_path, key, value)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (namespace_path, key)
                    DO UPDATE SET value = EXCLUDED.value, updated_at = NOW()
                    """,
                    (ns_str, key, psycopg2.extras.Json(value)),
                )
            conn.commit()
        finally:
            self._putconn(conn)

        # 索引向量：默认同步，可关闭让外部异步处理
        # Best practice：高吞吐场景设 sync_index=False，把索引扔队列异步消费，
        #               避免 embed() 服务抖动阻塞 KV 写入路径。
        if (
            self.embedding_backend is not None
            and self._sync_index
        ):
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
        """按 namespace + key 获取单条记录。

        不存在时返回 None。
        """
        ns_str = self._ns_to_str(namespace)
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT namespace_path, key, value, created_at, updated_at
                    FROM store_items
                    WHERE namespace_path = %s AND key = %s
                    """,
                    (ns_str, key),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                return self._row_to_item(row)
        finally:
            self._putconn(conn)

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        """删除一条记录。

        如果有 embedding_backend，同时从向量索引中移除。
        """
        ns_str = self._ns_to_str(namespace)
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM store_items WHERE namespace_path = %s AND key = %s",
                    (ns_str, key),
                )
            conn.commit()
        finally:
            self._putconn(conn)

        if self.embedding_backend is not None:
            self.embedding_backend.remove(ns_str, key)

    def list_keys(
        self,
        namespace: tuple[str, ...],
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoreItem]:
        """列出指定 namespace 下的记录，支持分页。

        结果按 key 升序排列。
        """
        ns_str = self._ns_to_str(namespace)
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT namespace_path, key, value, created_at, updated_at
                    FROM store_items
                    WHERE namespace_path = %s
                    ORDER BY key
                    LIMIT %s OFFSET %s
                    """,
                    (ns_str, limit, offset),
                )
                rows = cur.fetchall()
                return [self._row_to_item(row) for row in rows]
        finally:
            self._putconn(conn)

    def list_namespaces(
        self,
        prefix: tuple[str, ...] = (),
        *,
        match_conditions: tuple[Any, ...] | None = None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]:
        """列出所有命名空间，可按前缀过滤。

        返回去重的 namespace 元组列表。
        """
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                if prefix:
                    prefix_str = self._ns_to_str(prefix)
                    cur.execute(
                        "SELECT DISTINCT namespace_path FROM store_items "
                        "WHERE namespace_path = %s OR namespace_path LIKE %s",
                        (prefix_str, prefix_str + ".%"),
                    )
                else:
                    cur.execute(
                        "SELECT DISTINCT namespace_path FROM store_items"
                    )
                rows = cur.fetchall()
                namespaces = [self._str_to_ns(row[0]) for row in rows]
                namespaces = self._filter_namespaces(
                    namespaces,
                    match_conditions=match_conditions,
                    max_depth=max_depth,
                )
                return namespaces[offset:offset + limit]
        finally:
            self._putconn(conn)

    @staticmethod
    def _filter_namespaces(
        namespaces: list[tuple[str, ...]],
        *,
        match_conditions: tuple[Any, ...] | None,
        max_depth: int | None,
    ) -> list[tuple[str, ...]]:
        """按 LangGraph ListNamespacesOp 条件过滤 namespace。"""
        filtered: list[tuple[str, ...]] = []
        for namespace in namespaces:
            if max_depth is not None and len(namespace) > max_depth:
                continue
            if match_conditions and not all(
                PostgresStore._match_namespace(namespace, condition)
                for condition in match_conditions
            ):
                continue
            filtered.append(namespace)
        return sorted(filtered)

    @staticmethod
    def _match_namespace(namespace: tuple[str, ...], condition: Any) -> bool:
        """匹配 prefix/suffix 两类 namespace 条件。"""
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
        """无 embedding_backend 时的降级文本搜索。

        通过 ILIKE 对 value 的 JSON 文本做模糊匹配。
        """
        ns_str = self._ns_to_str(namespace)
        pattern = f"%{query}%" if query else None
        conn = self._getconn()
        try:
            with conn.cursor() as cur:
                clauses = ["namespace_path = %s"]
                params: list[Any] = [ns_str]
                if pattern is not None:
                    clauses.append("value::text ILIKE %s")
                    params.append(pattern)
                if filter:
                    clauses.append("value @> %s")
                    params.append(psycopg2.extras.Json(filter))
                params.extend([limit, offset])
                cur.execute(
                    f"""
                    SELECT namespace_path, key, value, created_at, updated_at
                    FROM store_items
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC, key
                    LIMIT %s OFFSET %s
                    """,
                    params,
                )
                rows = cur.fetchall()
                return [self._row_to_item(row) for row in rows]
        finally:
            self._putconn(conn)
