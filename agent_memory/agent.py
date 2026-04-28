"""配置助手 Agent 组装入口。

将 Checkpointer、Store、Middleware 组合成完整的 Agent。
支持两种模式：
- create_config_assistant：单 Agent（ReAct 循环）
- create_supervisor_agent：多 Agent Supervisor（一主多从）

Best practice 设计：
- Agent 实例本身**不持有**分布式锁（避免猴子补丁污染框架对象类型）
- 锁作为外层 helper 与 invoke 配合使用，调用方掌控锁的生命周期
- 这样 Agent 可以被任意框架（FastAPI / RPC / CLI）包装而不需修改
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.store.base import BaseStore
from langgraph.types import Command
from pydantic import BaseModel
from typing_extensions import TypedDict

from agent_memory.checkpointer.base import BaseCustomCheckpointer
from agent_memory.distributed import DistributedLock


# ── 单 Agent ──────────────────────────────────────────────────────────────────

def create_config_assistant(
    model: BaseChatModel,
    tools: list[BaseTool],
    checkpointer: BaseCustomCheckpointer,
    store: BaseStore | None = None,
    pre_model_hook: Callable | None = None,
) -> CompiledStateGraph:
    """组装完整的配置助手 Agent（单 Agent 模式）。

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


# ── 多 Agent Supervisor ────────────────────────────────────────────────────────

class SupervisorState(TypedDict):
    """Supervisor 图的共享 State。

    所有子 agent 共享同一个 messages 列表，保证上下文连贯。
    如需隔离子 agent 上下文，可在子 agent 内部使用 pre_model_hook 做投影。
    """
    messages: Annotated[list, add_messages]


class _RouteDecision(BaseModel):
    """Supervisor LLM 的路由决策输出（结构化输出用）。"""
    next: str
    reason: str = ""


def create_supervisor_agent(
    model: BaseChatModel,
    agents: dict[str, CompiledStateGraph],
    checkpointer: BaseCustomCheckpointer,
    store: BaseStore | None = None,
    system_prompt: str | None = None,
) -> CompiledStateGraph:
    """组装多 Agent Supervisor 图（一主多从模式）。

    Supervisor 负责路由决策，子 agent 负责具体执行。
    每个子 agent 执行完毕后自动回到 Supervisor，由 Supervisor 决定下一步。

    参数：
        model: 用于路由决策的 LLM（建议使用能力较强的模型）
        agents: 子 agent 字典，key 为 agent 名称，value 为编译好的子图。
            子图通常由 create_config_assistant 或 create_react_agent 生成。
        checkpointer: 短期记忆（必填），所有子 agent 共享同一个 checkpointer。
            LangGraph 通过 checkpoint_ns 自动隔离各子图的 checkpoint。
        store: 长期记忆（可选），注入后所有子 agent 均可读写同一 Store。
        system_prompt: Supervisor 的调度指令。不填则使用默认中文提示。
            提示中无需列出 agent 名称，函数会自动追加可选项说明。

    返回：
        编译好的 CompiledStateGraph，接口与单 Agent 完全一致，可直接 invoke。

    用法::

        researcher = create_config_assistant(model, [search_tool], checkpointer)
        coder      = create_config_assistant(model, [exec_tool],   checkpointer)

        supervisor = create_supervisor_agent(
            model=model,
            agents={"researcher": researcher, "coder": coder},
            checkpointer=checkpointer,
            store=store,
        )

        with with_distributed_lock(lock, thread_id):
            result = supervisor.invoke(
                {"messages": [{"role": "user", "content": "帮我研究并实现 X"}]},
                config={"configurable": {"thread_id": "session-1"}},
            )

    checkpoint_ns 说明：
        主图（supervisor）的 checkpoint 存在 checkpoint_ns="" 下。
        各子 agent 的 checkpoint 存在 checkpoint_ns="{agent_name}" 下。
        表结构无需修改，LangGraph 自动处理命名空间隔离。
    """
    agent_names = list(agents.keys())
    options_str = "、".join(agent_names)
    prompt = system_prompt or (
        f"你是任务调度员。根据对话内容，决定下一步派发给哪个专家 agent（{options_str}），"
        f"或者输出 FINISH 表示任务已完成、可以直接回复用户。"
        f"每次只选一个 agent 或 FINISH，不要同时选多个。"
    )

    def supervisor_node(state: SupervisorState) -> Command:
        """Supervisor 节点：调用 LLM 做路由决策，返回 Command 跳转到目标节点。"""
        decision = model.with_structured_output(_RouteDecision).invoke(
            [{"role": "system", "content": prompt}] + list(state["messages"])
        )
        next_node = decision.next.strip()
        # 防御：LLM 输出不在合法范围内时，直接结束
        if next_node not in agent_names:
            next_node = "FINISH"
        goto = END if next_node == "FINISH" else next_node
        return Command(goto=goto)

    builder = StateGraph(SupervisorState)
    builder.add_node("supervisor", supervisor_node)

    for name, agent in agents.items():
        builder.add_node(name, agent)
        # 子 agent 执行完毕后无条件回到 supervisor
        builder.add_edge(name, "supervisor")

    builder.set_entry_point("supervisor")

    compile_kwargs: dict[str, Any] = {"checkpointer": checkpointer}
    if store is not None:
        compile_kwargs["store"] = store

    return builder.compile(**compile_kwargs)


# ── 分布式锁 ──────────────────────────────────────────────────────────────────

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
    - 多 Agent Supervisor 场景下，锁仍然加在 thread_id 上，
      因为整个 Supervisor 图共享同一个 thread_id
    """
    if lock is None:
        yield
        return
    with lock.acquire(thread_id, timeout=timeout, blocking_timeout=blocking_timeout):
        yield
