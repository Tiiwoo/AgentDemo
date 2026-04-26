"""Store 模块。

提供 BaseCustomStore 基类、StoreItem 数据类，以及 EmbeddingBackend 向量检索抽象。
"""

from agent_memory.store.base import BaseCustomStore, StoreItem
from agent_memory.store.embedding import EmbeddingBackend, SimpleEmbeddingBackend

__all__ = ["BaseCustomStore", "StoreItem", "EmbeddingBackend", "SimpleEmbeddingBackend"]
