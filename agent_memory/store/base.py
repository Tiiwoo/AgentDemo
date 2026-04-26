"""分布式长期记忆 Store 基类定义。

提供 KV 存储操作接口和可选的语义检索能力（通过注入 EmbeddingBackend）。
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langgraph.store.base import BaseStore


@dataclass
class StoreItem:
    """Store 中的一条记录。"""
    namespace: tuple[str, ...]
    key: str
    value: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    def dict(self) -> dict[str, Any]:
        """兼容 LangGraph Item 的 dict() 视图。"""
        return {
            "namespace": list(self.namespace),
            "key": self.key,
            "value": self.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class BaseCustomStore(BaseStore, ABC):
    """分布式 Store 基类。

    职责：跨 thread 的长期记忆 KV 存储。
    向量检索通过 embedding_backend 可选注入，不影响 KV 基础功能。
    """

    def __init__(self, embedding_backend: "EmbeddingBackend | None" = None):
        super().__init__()
        self.embedding_backend = embedding_backend

    def batch(self, ops: Iterable[Any]) -> list[Any]:
        """实现 LangGraph BaseStore 的批量操作协议。"""
        results: list[Any] = []
        for op in ops:
            op_name = op.__class__.__name__
            if op_name == "GetOp":
                results.append(
                    self.get(
                        op.namespace,
                        op.key,
                        refresh_ttl=getattr(op, "refresh_ttl", True),
                    )
                )
            elif op_name == "PutOp":
                if op.value is None:
                    self.delete(op.namespace, op.key)
                else:
                    self.put(
                        op.namespace,
                        op.key,
                        op.value,
                        index=getattr(op, "index", None),
                        ttl=getattr(op, "ttl", None),
                    )
                results.append(None)
            elif op_name == "SearchOp":
                results.append(
                    self.search(
                        op.namespace_prefix,
                        query=getattr(op, "query", None),
                        filter=getattr(op, "filter", None),
                        limit=getattr(op, "limit", 10),
                        offset=getattr(op, "offset", 0),
                        refresh_ttl=getattr(op, "refresh_ttl", True),
                    )
                )
            elif op_name == "ListNamespacesOp":
                results.append(
                    self.list_namespaces(
                        match_conditions=getattr(op, "match_conditions", None),
                        max_depth=getattr(op, "max_depth", None),
                        limit=getattr(op, "limit", 100),
                        offset=getattr(op, "offset", 0),
                    )
                )
            else:
                raise NotImplementedError(f"不支持的 Store 操作: {op_name}")
        return results

    async def abatch(self, ops: Iterable[Any]) -> list[Any]:
        """异步调用方下复用同步 batch 实现。"""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.batch, tuple(ops))

    # ── KV 基础操作 ──

    @abstractmethod
    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict,
        *,
        index: Any = None,
        ttl: float | None = None,
    ) -> None:
        """写入或更新一条记录。"""
        ...

    @abstractmethod
    def get(
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool = True,
    ) -> StoreItem | None:
        """按 namespace + key 获取单条记录，不存在返回 None。"""
        ...

    @abstractmethod
    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        """删除一条记录。"""
        ...

    @abstractmethod
    def list_keys(self, namespace: tuple[str, ...],
                  limit: int = 100, offset: int = 0) -> list[StoreItem]:
        """列出指定 namespace 下的记录，支持分页。"""
        ...

    @abstractmethod
    def list_namespaces(
        self,
        prefix: tuple[str, ...] = (),
        *,
        match_conditions: tuple[Any, ...] | None = None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]:
        """列出所有命名空间，可按前缀过滤。"""
        ...

    # ── 搜索 ──

    def search(
        self,
        namespace_prefix: tuple[str, ...] | None = None,
        query: str | None = None,
        *,
        namespace: tuple[str, ...] | None = None,
        filter: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: bool = True,
        embed_key: str = "text",
    ) -> list[StoreItem]:
        """有 embedding_backend 走语义搜索，否则由子类实现文本匹配降级。"""
        target_namespace = namespace_prefix if namespace_prefix is not None else namespace
        if target_namespace is None:
            raise ValueError("必须提供 namespace_prefix 或 namespace")
        if self.embedding_backend is not None and query:
            query_emb = self.embedding_backend.embed([query])[0]
            ns_str = ".".join(target_namespace)
            keys = self.embedding_backend.search(ns_str, query_emb, limit=limit + offset)
            keys = keys[offset:]
            return [
                item
                for k in keys
                if (item := self.get(target_namespace, k)) is not None
            ]
        return self._fallback_search(
            target_namespace,
            query,
            limit=limit,
            offset=offset,
            filter=filter,
        )

    def _fallback_search(
        self,
        namespace: tuple[str, ...],
        query: str | None,
        *,
        limit: int,
        offset: int,
        filter: dict[str, Any] | None,
    ) -> list[StoreItem]:
        """无 embedding_backend 时的降级搜索，子类可覆盖。"""
        return []

    # ── 生命周期 ──

    @abstractmethod
    def setup(self) -> None:
        """初始化存储（建表、连接池等）。"""
        ...

    @abstractmethod
    def ping(self) -> bool:
        """健康检查，返回存储是否可用。"""
        ...

    @abstractmethod
    def close(self) -> None:
        """释放资源、关闭连接。"""
        ...

    def __enter__(self):
        self.setup()
        return self

    def __exit__(self, *args):
        self.close()
