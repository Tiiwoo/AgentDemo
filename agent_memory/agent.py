"""配置助手 Agent 组装入口。

将 Checkpointer、Store、Middleware 组合成完整的 Agent。

Best practice 设计：
- Agent 实例本身**不持有**分布式锁（避免猴子补丁污染框架对象类型）
- 锁作为外层 helper 与 invoke 配合使用，调用方掌控锁的生命周期
- 这样 Agent 可以被任意框架（FastAPI / RPC / CLI）包装而不需修改
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.store.base import BaseStore

from agent_memory.checkpointer.base import BaseCustomCheckpointer
from agent_memory.distributed import DistributedLock


def create_config_assistant(
    model: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCustomCheckpointer,
    store: BaseStore | None = None,
    pre_model_hook: Callable | None = None,
) -> CompiledStateGraph:
    """组装完整的配置助手 Agent。

    参数：
        model: LLM 模型实例
        tools: 工具列表（含 MCP 工具 + RAG 检索工具）
        checkpointer: 短期记忆（Checkpointer 实现，必填）
        store: 长期记忆（Store 实现，可选）
        pre_model_hook: 调用 LLM 前的消息投影 hook（trimming / summarization）。
            **必须**返回 ``{"llm_input_messages": [...]}``，不要直接修改 messages。

    返回：
        编译好的 LangGraph CompiledStateGraph，可直接 invoke。

    分布式锁单独通过 ``with_distributed_lock`` 上下文管理器使用，避免污染 agent 对象。

    Best practice 用法::

        agent = create_config_assistant(model, tools, checkpointer, store, hook)

        with with_distributed_lock(lock, thread_id):
            result = agent.invoke(
                {"messages": [...]},
                {"configurable": {"thread_id": thread_id}},
            )
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "tools": tools,
        "checkpointer": checkpointer,
    }
    if store is not None:
        kwargs["store"] = store
    if pre_model_hook is not None:
        kwargs["pre_model_hook"] = pre_model_hook

    return create_react_agent(**kwargs)


@contextmanager
def with_distributed_lock(
    lock: DistributedLock | None,
    thread_id: str,
    *,
    timeout: int = 30,
    blocking_timeout: int = 5,
) -> Iterator[None]:
    """统一的"分布式锁包裹 invoke"上下文管理器。

    传入 ``None`` 时退化为直通（便于本地开发不依赖 Redis）。

    Best practice：
    - 锁粒度 = thread_id，不要粗化到 user_id（用户多 thread 应能并行）
    - 用上下文管理器而非装饰器，方便在异常路径上正确释放
    """
    if lock is None:
        yield
        return
    with lock.acquire(thread_id, timeout=timeout, blocking_timeout=blocking_timeout):
        yield
