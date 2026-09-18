"""在调用 DeepSeek 前清洗 LangChain 消息历史。

VoiceAgent 使用 ``InMemorySaver`` 保存多轮会话。如果一次工具调用在
``AIMessage(tool_calls=...)`` 已写入检查点、对应 ``ToolMessage`` 尚未写入时被
用户中断，下一轮会恢复出不完整历史。OpenAI/DeepSeek Chat Completions 协议
要求每个 tool_call_id 后面都有连续的 ToolMessage，否则直接返回 400。

本中间件只清洗即将发送给模型的消息副本，不修改检查点，也不改变前端展示。
完整工具调用组原样保留；不完整 tool_calls、孤立 ToolMessage、解析失败的
invalid_tool_calls，以及 Provider 不支持的内部 content block 会被移除。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, ToolMessage


logger = logging.getLogger("voice_agent.middleware.message_sanitize")

# DeepSeek 的 Chat Completions 接口可以稳定接收这些普通文本块。
TEXT_BLOCK_TYPES = {"text", "input_text", "output_text", "plain_text"}

# 这些是 LangChain/Provider 的内部工具状态，不应作为 AIMessage.content 发送。
NON_TEXT_TOOL_BLOCK_TYPES = {
    "invalid_tool_call",
    "tool_call",
    "tool_call_chunk",
    "server_tool_call",
    "server_tool_call_chunk",
    "server_tool_result",
}


def _text_from_content_block(block: dict[str, Any]) -> str:
    """从一个结构化 content block 中提取可发送的文本。"""

    block_type = block.get("type")
    if block_type in NON_TEXT_TOOL_BLOCK_TYPES:
        return ""
    if block_type in TEXT_BLOCK_TYPES:
        for key in ("text", "content"):
            value = block.get(key)
            if isinstance(value, str):
                return value
        return ""

    # 对未知块保持保守：只有明确存在字符串文本字段时才保留。
    for key in ("text", "content"):
        value = block.get(key)
        if isinstance(value, str):
            return value
    return ""


def _is_valid_tool_call(tool_call: Any) -> bool:
    """判断对象是否包含可用于工具消息配对的完整 name 和 id。"""

    if not isinstance(tool_call, dict):
        return False
    if tool_call.get("type") == "invalid_tool_call":
        return False
    return isinstance(tool_call.get("name"), str) and isinstance(
        tool_call.get("id"), str
    )


def _tool_call_from_content_block(
    block: dict[str, Any],
) -> dict[str, Any] | None:
    """从 content block 恢复一个完整的标准 tool_call。"""

    if block.get("type") != "tool_call":
        return None
    tool_call = {
        "id": block.get("id"),
        "name": block.get("name"),
        "args": block.get("args") if isinstance(block.get("args"), dict) else {},
    }
    return tool_call if _is_valid_tool_call(tool_call) else None


def _tool_calls_from_content(content: Any) -> list[dict[str, Any]]:
    """从消息 content 列表中恢复并去重合法 tool_calls。"""

    if not isinstance(content, list):
        return []
    tool_calls: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in content:
        if not isinstance(item, dict):
            continue
        tool_call = _tool_call_from_content_block(item)
        if tool_call is None:
            continue
        tool_call_id = tool_call["id"]
        if tool_call_id in seen_ids:
            continue
        seen_ids.add(tool_call_id)
        tool_calls.append(tool_call)
    return tool_calls


def sanitize_message_content(content: Any) -> str:
    """将任意 LangChain message content 清洗为普通字符串。"""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict):
                text = _text_from_content_block(item)
                if text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _sanitize_additional_kwargs(value: Any) -> Any:
    """递归移除 additional_kwargs 中的 invalid_tool_calls 痕迹。"""

    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        for key, child in value.items():
            if key == "invalid_tool_calls":
                continue
            cleaned[key] = _sanitize_additional_kwargs(child)
        return cleaned
    if isinstance(value, list):
        result: list[Any] = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "invalid_tool_call":
                continue
            result.append(_sanitize_additional_kwargs(item))
        return result
    return value


def _sanitize_ai_message(message: AIMessage) -> AIMessage:
    """清洗 AIMessage，同时保留完整、合法的工具调用。"""

    content = sanitize_message_content(message.content)
    tool_calls: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    candidates = [*message.tool_calls, *_tool_calls_from_content(message.content)]
    for tool_call in candidates:
        if not _is_valid_tool_call(tool_call):
            continue
        tool_call_id = tool_call["id"]
        if tool_call_id in seen_ids:
            continue
        seen_ids.add(tool_call_id)
        tool_calls.append(tool_call)

    return message.model_copy(
        update={
            "content": content,
            "tool_calls": tool_calls,
            "invalid_tool_calls": [],
            "additional_kwargs": _sanitize_additional_kwargs(
                message.additional_kwargs
            ),
        }
    )


def sanitize_message_for_model(message: AnyMessage) -> AnyMessage:
    """清洗单条消息并返回新对象，不修改检查点里的原消息。"""

    if isinstance(message, AIMessage):
        return _sanitize_ai_message(message)
    if isinstance(message, BaseMessage):
        return message.model_copy(
            update={"content": sanitize_message_content(message.content)}
        )
    return message


def _tool_message_call_id(message: AnyMessage) -> str | None:
    """读取有效 ToolMessage 的 tool_call_id。"""

    if isinstance(message, ToolMessage):
        value = message.tool_call_id
        return value if isinstance(value, str) and value else None
    return None


def _ai_tool_call_ids(message: AnyMessage) -> set[str]:
    """读取 AIMessage 中全部合法 tool_call_id。"""

    if not isinstance(message, AIMessage):
        return set()
    return {
        tool_call["id"]
        for tool_call in message.tool_calls
        if isinstance(tool_call, dict) and isinstance(tool_call.get("id"), str)
    }


def _assistant_tool_calls_are_matched(
    messages: list[AnyMessage],
    index: int,
    tool_call_ids: set[str],
) -> bool:
    """检查一条 AIMessage 的所有调用是否被后续连续工具消息完整响应。"""

    expected = set(tool_call_ids)
    seen: set[str] = set()
    cursor = index + 1
    while cursor < len(messages):
        tool_call_id = _tool_message_call_id(messages[cursor])
        if tool_call_id is None:
            break
        if tool_call_id not in expected or tool_call_id in seen:
            return False
        seen.add(tool_call_id)
        cursor += 1
    return seen == expected


def _remove_unmatched_tool_calls(message: AIMessage) -> AIMessage:
    """移除残缺调用及 Provider 可能再次序列化的原始 tool_calls 字段。"""

    additional_kwargs = dict(message.additional_kwargs)
    # ChatOpenAI 在 message.tool_calls 为空时会回退读取 additional_kwargs 中的
    # tool_calls，因此两处必须同时删除，否则请求中仍会出现残缺调用。
    additional_kwargs.pop("tool_calls", None)
    return message.model_copy(
        update={
            "tool_calls": [],
            "invalid_tool_calls": [],
            "additional_kwargs": additional_kwargs,
        }
    )


def sanitize_messages_for_model(messages: list[AnyMessage]) -> list[AnyMessage]:
    """清洗消息序列，并保证 assistant/tool 消息满足严格配对协议。

    带 tool_calls 的 assistant 消息后必须紧跟对应 ToolMessage，且每个调用 ID
    正好出现一次。任意一个结果缺失时会清除整组调用；随后出现的孤立
    ToolMessage 也会被丢弃。完整配对组则保持原顺序。
    """

    first_pass = [sanitize_message_for_model(message) for message in messages]
    cleaned: list[AnyMessage] = []
    pending_tool_call_ids: set[str] = set()

    for index, message in enumerate(first_pass):
        if isinstance(message, AIMessage):
            tool_call_ids = _ai_tool_call_ids(message)
            if tool_call_ids and not _assistant_tool_calls_are_matched(
                first_pass, index, tool_call_ids
            ):
                logger.warning(
                    "清除未完整响应的工具调用：tool_call_ids=%s",
                    sorted(tool_call_ids),
                )
                message = _remove_unmatched_tool_calls(message)
                tool_call_ids = set()
            pending_tool_call_ids = set(tool_call_ids)
            cleaned.append(message)
            continue

        tool_call_id = _tool_message_call_id(message)
        if tool_call_id is not None:
            if tool_call_id not in pending_tool_call_ids:
                logger.warning(
                    "丢弃孤立 ToolMessage：tool_call_id=%s", tool_call_id
                )
                continue
            pending_tool_call_ids.remove(tool_call_id)
            cleaned.append(message)
            continue

        # 遇到普通消息说明上一组工具响应已经结束。
        pending_tool_call_ids.clear()
        cleaned.append(message)

    return cleaned


def _message_changed(before: AnyMessage, after: AnyMessage) -> bool:
    """判断清洗前后是否变化，用于输出诊断日志。"""

    try:
        return before.model_dump() != after.model_dump()
    except Exception:
        return before != after


class MessageSanitizeMiddleware(AgentMiddleware):
    """在每次同步或异步模型调用前清洗消息副本。"""

    state_schema = AgentState

    def _clean_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """同时清洗 request.messages 和 state 中可能被其他中间件读取的消息。"""

        cleaned_messages = sanitize_messages_for_model(list(request.messages))
        state = dict(request.state)
        state_messages = state.get("messages")
        if isinstance(state_messages, list):
            cleaned_state_messages = sanitize_messages_for_model(state_messages)
            state["messages"] = cleaned_state_messages
        else:
            cleaned_state_messages = []

        changed_count = sum(
            1
            for before, after in zip(
                request.messages, cleaned_messages, strict=False
            )
            if _message_changed(before, after)
        )
        if changed_count:
            logger.info(
                "模型消息清洗完成：request_messages=%s changed=%s "
                "state_messages=%s",
                len(cleaned_messages),
                changed_count,
                len(cleaned_state_messages),
            )
        return request.override(messages=cleaned_messages, state=state)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """同步模型调用入口。"""

        return handler(self._clean_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """VoiceAgent 流式异步模型调用入口。"""

        return await handler(self._clean_request(request))
