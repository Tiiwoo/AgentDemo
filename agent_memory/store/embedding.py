from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class EmbeddingBackend(ABC):
    """向量检索抽象，独立于 Store 的 KV 存储。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """文本转向量。"""

    @abstractmethod
    def index(self, namespace: str, key: str, embedding: list[float]) -> None:
        """将一条记录的向量加入索引。"""

    @abstractmethod
    def remove(self, namespace: str, key: str) -> None:
        """从索引中移除。"""

    @abstractmethod
    def search(self, namespace: str, query_embedding: list[float],
               limit: int = 5) -> list[str]:
        """返回最相似的 key 列表（按相似度降序）。"""

    def setup(self) -> None:
        pass

    def close(self) -> None:
        pass


class SimpleEmbeddingBackend(EmbeddingBackend):
    """纯内存 embedding 后端，用于开发和测试。

    使用 sentence-transformers 本地模型做 embedding，
    numpy 余弦相似度做检索。不需要外部服务。
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None
        # namespace -> {key: embedding_vector}
        self._index: dict[str, dict[str, np.ndarray]] = {}

    def _get_model(self):
        """延迟加载模型。"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        embeddings = model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def index(self, namespace: str, key: str, embedding: list[float]) -> None:
        if namespace not in self._index:
            self._index[namespace] = {}
        self._index[namespace][key] = np.array(embedding, dtype=np.float32)

    def remove(self, namespace: str, key: str) -> None:
        if namespace in self._index:
            self._index[namespace].pop(key, None)

    def search(self, namespace: str, query_embedding: list[float],
               limit: int = 5) -> list[str]:
        ns_data = self._index.get(namespace, {})
        if not ns_data:
            return []
        query_vec = np.array(query_embedding, dtype=np.float32)
        # 余弦相似度（向量已归一化时等价于点积）
        scores = []
        for key, vec in ns_data.items():
            sim = float(np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec) + 1e-9))
            scores.append((key, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [k for k, _ in scores[:limit]]
