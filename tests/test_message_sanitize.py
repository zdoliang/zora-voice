"""消息清洗中间件的工具调用配对与不可变性测试。"""

import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.tool import invalid_tool_call

from agent.middleware.message_sanitize import sanitize_messages_for_model


def _tool_call(call_id: str, query: str = "天气") -> dict:
    """创建测试使用的标准 LangChain tool_call。"""

    return {
        "name": "web_search",
        "args": {"query": query},
        "id": call_id,
        "type": "tool_call",
    }


def _raw_openai_tool_call(call_id: str) -> dict:
    """创建 additional_kwargs 中常见的 OpenAI 原始工具调用结构。"""

    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "web_search",
            "arguments": '{"query":"天气"}',
        },
    }


class MessageSanitizeTests(unittest.TestCase):
    """验证发送给 DeepSeek 的消息始终满足工具调用配对要求。"""

    def test_plain_messages_are_preserved(self):
        """不含工具调用的普通用户和助手文本不应被删除或改写。"""

        messages = [HumanMessage(content="你好"), AIMessage(content="你好。")]

        cleaned = sanitize_messages_for_model(messages)

        self.assertEqual([message.content for message in cleaned], ["你好", "你好。"])
        self.assertEqual(len(cleaned), 2)

    def test_complete_tool_call_group_is_preserved(self):
        """完整的 assistant/tool 配对必须保留，保证 Agent 能使用搜索结果。"""

        call = _tool_call("call-complete")
        messages = [
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(content="晴，30 摄氏度", tool_call_id="call-complete"),
            AIMessage(content="今天是晴天。"),
        ]

        cleaned = sanitize_messages_for_model(messages)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned[0].tool_calls[0]["id"], "call-complete")
        self.assertEqual(cleaned[1].tool_call_id, "call-complete")

    def test_unmatched_tool_call_is_removed_from_both_fields(self):
        """缺少 ToolMessage 时同时清除标准字段和 OpenAI 备用字段。"""

        message = AIMessage(
            content="",
            tool_calls=[_tool_call("call-missing")],
            additional_kwargs={
                "tool_calls": [_raw_openai_tool_call("call-missing")]
            },
        )

        cleaned = sanitize_messages_for_model([message, HumanMessage(content="继续")])

        self.assertEqual(cleaned[0].tool_calls, [])
        self.assertNotIn("tool_calls", cleaned[0].additional_kwargs)

    def test_partial_multi_tool_results_remove_the_whole_group(self):
        """多工具调用缺少任一结果时，整组调用和已有的孤立结果都应清除。"""

        messages = [
            AIMessage(
                content="",
                tool_calls=[_tool_call("call-a"), _tool_call("call-b")],
            ),
            ToolMessage(content="结果 A", tool_call_id="call-a"),
            HumanMessage(content="新的问题"),
        ]

        cleaned = sanitize_messages_for_model(messages)

        self.assertEqual(cleaned[0].tool_calls, [])
        self.assertFalse(any(isinstance(item, ToolMessage) for item in cleaned))
        self.assertEqual(cleaned[-1].content, "新的问题")

    def test_orphan_tool_message_is_removed(self):
        """没有前置 assistant.tool_calls 的 ToolMessage 不能发送给模型。"""

        messages = [
            HumanMessage(content="你好"),
            ToolMessage(content="孤立结果", tool_call_id="unknown-call"),
        ]

        cleaned = sanitize_messages_for_model(messages)

        self.assertEqual(len(cleaned), 1)
        self.assertIsInstance(cleaned[0], HumanMessage)

    def test_invalid_tool_calls_and_internal_blocks_are_removed(self):
        """解析失败的工具调用和内部 block 不应进入 DeepSeek 请求。"""

        message = AIMessage(
            content=[
                {"type": "text", "text": "可保留文本"},
                {"type": "invalid_tool_call", "id": "bad"},
            ],
            invalid_tool_calls=[
                invalid_tool_call(
                    name="web_search",
                    args="{",
                    id="bad",
                    error="JSON 解析失败",
                )
            ],
            additional_kwargs={"invalid_tool_calls": [{"id": "bad"}]},
        )

        cleaned = sanitize_messages_for_model([message])

        self.assertEqual(cleaned[0].content, "可保留文本")
        self.assertEqual(cleaned[0].invalid_tool_calls, [])
        self.assertNotIn("invalid_tool_calls", cleaned[0].additional_kwargs)

    def test_original_checkpoint_message_is_not_modified(self):
        """清洗必须返回副本，不能原地污染 InMemorySaver 中的消息。"""

        original = AIMessage(
            content="",
            tool_calls=[_tool_call("call-original")],
            additional_kwargs={
                "tool_calls": [_raw_openai_tool_call("call-original")]
            },
        )
        before = original.model_dump()

        cleaned = sanitize_messages_for_model([original])

        self.assertEqual(original.model_dump(), before)
        self.assertEqual(len(original.tool_calls), 1)
        self.assertEqual(cleaned[0].tool_calls, [])


if __name__ == "__main__":
    unittest.main()
