"""基于 Redis Stack (RediSearch) 的向量检索后端。

利用 RediSearch 的 VECTOR HNSW 索引实现高性能语义搜索，
适合公司分布式 Redis 环境（已启用 RediSearch 模块）。

数据结构：
- 每条向量存为 Hash:  emb:{namespace}:{key}
  字段: ns (TAG), embedding (FLOAT32 字节)
- FT 索引 "store_emb_idx"，前缀 "emb:"，
  对 ns 字段做 TAG 过滤，对 embedding 字段做 HNSW KNN 搜索
"""

from __future__ import annotations

import struct
from typing import Optional

import numpy as np
import redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from agent_memory.store.embedding import EmbeddingBackend


def _escape_tag(value: str) -> str:
    """转义 RediSearch TAG 查询中的特殊字符。"""
    special = r".,<>{}[]\"':;!@#$%^&*()-+=~/ "
    out = []
    for ch in value:
        if ch in special:
            out.append("\\")
        out.append(ch)
    return "".join(out)


def _vec_to_bytes(vec: list[float] | np.ndarray) -> bytes:
    """将向量转为 FLOAT32 小端字节序（RediSearch VECTOR 字段格式）。"""
    if isinstance(vec, np.ndarray):
        return vec.astype(np.float32).tobytes()
    return struct.pack(f"<{len(vec)}f", *vec)


class RedisVectorEmbeddingBackend(EmbeddingBackend):
    """基于 Redis Stack 的分布式向量检索后端。

    使用 sentence-transformers 做 embedding，RediSearch HNSW 做近似最近邻检索。
    与 SimpleEmbeddingBackend 同接口，可无缝替换。

    前置条件：Redis 需加载 RediSearch 模块（redis-stack 或公司分布式 Redis）。
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        index_name: str = "store_emb_idx",
        key_prefix: str = "emb:",
        dim: int = 384,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_connections: int = 20,
        ttl_seconds: int | None = None,
    ) -> None:
        self._redis_url = redis_url
        self._index_name = index_name
        self._key_prefix = key_prefix
        self._dim = dim
        self._model_name = model_name
        self._max_connections = max_connections
        self._ttl_seconds = ttl_seconds
        self._model = None
        self._pool: Optional[redis.ConnectionPool] = None
        self._redis: Optional[redis.Redis] = None

    def _get_model(self):
        """延迟加载 sentence-transformers 模型。"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def setup(self) -> None:
        """初始化 Redis 连接池并创建 RediSearch 索引（幂等）。"""
        self._pool = redis.ConnectionPool.from_url(
            self._redis_url,
            max_connections=self._max_connections,
            decode_responses=False,
        )
        self._redis = redis.Redis(connection_pool=self._pool)

        try:
            self._redis.ft(self._index_name).info()
        except redis.ResponseError:
            # 索引不存在，创建
            schema = (
                TagField("ns"),
                VectorField(
                    "embedding",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self._dim,
                        "DISTANCE_METRIC": "COSINE",
                    },
                ),
            )
            definition = IndexDefinition(
                prefix=[self._key_prefix],
                index_type=IndexType.HASH,
            )
            self._redis.ft(self._index_name).create_index(
                schema, definition=definition
            )

    def close(self) -> None:
        """关闭连接池。"""
        if self._pool is not None:
            self._pool.disconnect()
            self._pool = None
            self._redis = None

    def _hash_key(self, namespace: str, key: str) -> str:
        return f"{self._key_prefix}{namespace}:{key}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        embeddings = model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def index(self, namespace: str, key: str, embedding: list[float]) -> None:
        """将向量写入 Redis Hash，RediSearch 自动索引。"""
        hkey = self._hash_key(namespace, key)
        self._redis.hset(
            hkey,
            mapping={
                "ns": namespace.encode("utf-8"),
                "embedding": _vec_to_bytes(embedding),
            },
        )
        if self._ttl_seconds is not None:
            self._redis.expire(hkey, self._ttl_seconds)

    def remove(self, namespace: str, key: str) -> None:
        """从索引中移除（删除 Hash 键，RediSearch 自动同步）。"""
        self._redis.delete(self._hash_key(namespace, key))

    def search(
        self,
        namespace: str,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[str]:
        """KNN 搜索，返回最相似的 key 列表（按相似度降序）。"""
        escaped_ns = _escape_tag(namespace)
        q = (
            Query(f"(@ns:{{{escaped_ns}}})=>[KNN {limit} @embedding $vec AS score]")
            .sort_by("score")
            .return_fields("score")
            .paging(0, limit)
            .dialect(2)
        )
        params = {"vec": _vec_to_bytes(query_embedding)}
        result = self._redis.ft(self._index_name).search(q, query_params=params)

        keys: list[str] = []
        prefix_len = len(self._key_prefix) + len(namespace) + 1  # "emb:{ns}:" 的长度
        for doc in result.docs:
            doc_id = doc.id if isinstance(doc.id, str) else doc.id.decode("utf-8")
            # doc_id 格式: "emb:{namespace}:{key}"
            item_key = doc_id[prefix_len:]
            keys.append(item_key)
        return keys
