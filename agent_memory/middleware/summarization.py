"""摘要压缩 hook，将老消息压缩为摘要。

Best practice：
1. 用 ``llm_input_messages`` 投影到 LLM，而非修改 state（避免污染 Checkpointer/Saver 的全量历史）。
2. 摘要本身可以选择性写回 state（用 RemoveMessage + 新 SystemMessage），
   作为永久性压缩；本实现默认走纯投影模式，更安全可恢复。
3. 摘要模型用小模型，trigger_threshold 设大一点避免频繁触发。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage


def _split_preserving_tool_pairs(
    messages: list[AnyMessage],
    keep_recent: int,
) -> tuple[list[AnyMessage], list[AnyMessage]]:
    """切分消息时避免 recent 以孤立 ToolMessage 开头。"""
    cut = max(len(messages) - keep_recent, 0)
    while cut > 0 and cut < len(messages) and isinstance(messages[cut], ToolMessage):
        cut -= 1
    return messages[:cut], messages[cut:]


def create_summarization_hook(
    summary_model: BaseChatModel,
    trigger_threshold: int = 10,
    keep_recent: int = 6,
) -> Callable:
    """创建摘要压缩 hook（pre_model_hook 协议）。

    参数：
        summary_model: 用于生成摘要的模型（建议用小模型省成本）
        trigger_threshold: 消息数超过此值才触发摘要
        keep_recent: 保留最近 N 条消息不做摘要

    返回值约定：
        返回 ``{"llm_input_messages": [...]}``，仅作为本次 LLM 调用的视图。
        Checkpointer/Saver 中仍是全量历史，下一轮调用还会重新基于全量做摘要（结果可缓存）。

    流程：
        1. 消息数 <= trigger_threshold → 不处理（返回空 dict 表示不修改）
        2. 否则：保留 system + 老消息摘要 + 最近 N 条 → 投影到 LLM
    """

    def hook(state: dict[str, Any]) -> dict[str, Any]:
        messages: list[AnyMessage] = state.get("messages", [])
        if len(messages) <= trigger_threshold:
            return {}

        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        non_system = [m for m in messages if not isinstance(m, SystemMessage)]

        if len(non_system) <= keep_recent:
            return {}

        old_messages, recent_messages = _split_preserving_tool_pairs(
            non_system,
            keep_recent,
        )
        if not old_messages:
            return {}

        # 生成摘要：用小模型，把老消息压缩成一段话
        summary_prompt = HumanMessage(
            content=(
                "请用中文对以下对话历史生成一段简洁的摘要，"
                "保留关键信息和决策：\n\n"
                + "\n".join(
                    f"{m.type}: {m.content}" for m in old_messages if m.content
                )
            )
        )
        summary_response = summary_model.invoke([summary_prompt])
        summary_msg = SystemMessage(
            content=f"之前的对话摘要：{summary_response.content}"
        )

        # ⚠️ 关键：返回 llm_input_messages 投影，不修改 state
        return {
            "llm_input_messages": system_msgs + [summary_msg] + recent_messages,
        }

    return hook
