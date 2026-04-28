"""agent_memory 包

提供分布式 Agent Memory & Context 管理系统。

主要组件：
- checkpointer: 短期记忆（thread 内 state 快照）
- store: 长期记忆（跨 thread 的 KV 存储 + 可选向量检索）
- middleware: Context 管理（消息裁剪/摘要压缩）
- distributed: 分布式辅助（分布式锁）
- agent: Agent 工厂（单 Agent / Supervisor 多 Agent）
"""

__version__ = "0.2.0"

from agent_memory.config import MemoryConfig
from agent_memory.agent import (
    create_config_assistant,
    create_supervisor_agent,
    with_distributed_lock,
    SupervisorState,
)

__all__ = [
    "MemoryConfig",
    "create_config_assistant",
    "create_supervisor_agent",
    "with_distributed_lock",
    "SupervisorState",
]
