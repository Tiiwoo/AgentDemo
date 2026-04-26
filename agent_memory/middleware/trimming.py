"""消息裁剪 hook，防止上下文溢出。

Best practice：返回 ``{"llm_input_messages": ...}`` 而不是 ``{"messages": ...}``。
- ``llm_input_messages`` 只影响"这次送给 LLM 的内容"，不写回 state。
- 直接返回 ``{"messages": ...}`` 会触发 ``add_messages`` reducer 把裁剪后的消息
  当成"追加"，导致 state 被破坏。

Checkpointer/Saver 始终存全量历史，hook 只是按需投影。这是 CQRS 模式的经典应用。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import AnyMessage
from langchain_core.messages.utils import trim_messages, count_tokens_approximately


def create_trimming_hook(
    max_tokens: int = 4000,
    strategy: str = "last",
    keep_system: bool = True,
    start_on: str = "human",
) -> Callable:
    """创建消息裁剪 hook（pre_model_hook 协议）。

    参数：
        max_tokens: 允许送给 LLM 的最大 token 数
        strategy: 裁剪策略，"last" 保留最近的消息
        keep_system: 始终保留 system prompt
        start_on: 截断后开头必须是该角色的消息（防止 AI/Tool 消息开头）

    返回值约定：
        返回 ``{"llm_input_messages": [...]}``，仅作为本次 LLM 调用的视图，
        不会回写 state，从而保证 Checkpointer/Saver 中存的仍是全量历史。
    """

    def hook(state: dict[str, Any]) -> dict[str, Any]:
        messages: list[AnyMessage] = state.get("messages", [])
        if not messages:
            return {}

        trimmed = trim_messages(
            messages,
            max_tokens=max_tokens,
            token_counter=count_tokens_approximately,
            strategy=strategy,
            allow_partial=False,
            include_system=keep_system,
            start_on=start_on,
        )
        # ⚠️ 关键：用 llm_input_messages 而不是 messages，避免 reducer 误追加
        return {"llm_input_messages": trimmed}

    return hook
