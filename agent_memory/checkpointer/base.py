"""分布式 Checkpointer 基类模块。"""

from abc import ABC, abstractmethod

from langgraph.checkpoint.base import BaseCheckpointSaver


class BaseCustomCheckpointer(BaseCheckpointSaver, ABC):
    """分布式 Checkpointer 基类。

    子类必须实现：
    ── 继承自 BaseCheckpointSaver 的 4 个核心方法 ──
    - put(config, checkpoint, metadata, new_versions) -> RunnableConfig
    - get_tuple(config) -> Optional[CheckpointTuple]
    - list(config, *, filter, before, limit) -> Iterator[CheckpointTuple]
    - put_writes(config, writes, task_id, task_path) -> None

    ── 本基类新增的分布式接口 ──
    - setup() -> None        # 初始化存储（建表等），必须幂等
    - ping() -> bool         # 健康检查
    - close() -> None        # 释放连接/连接池
    """

    @abstractmethod
    def setup(self) -> None:
        """初始化存储（建表等），必须幂等。"""

    @abstractmethod
    def ping(self) -> bool:
        """健康检查，返回 True 表示连接正常。"""

    @abstractmethod
    def close(self) -> None:
        """释放连接/连接池。"""

    def __enter__(self):
        self.setup()
        return self

    def __exit__(self, *args):
        self.close()
