"""验证 Qwen 实时 TTS 的 server_commit 中断行为。"""

import unittest

from agent.providers.aliyun_tts import AliyunRealtimeTts


class _FakeTtsClient:
    """记录中断调用，并禁止测试代码误用文本缓冲 clear。"""

    def __init__(self) -> None:
        self.cancel_count = 0

    def cancel_response(self) -> None:
        """模拟停止当前服务端语音响应。"""

        self.cancel_count += 1

    def clear_appended_text(self) -> None:
        """server_commit 下调用此方法应立即让测试失败。"""

        raise AssertionError("server_commit 模式禁止 clear_appended_text")


class AliyunRealtimeTtsTests(unittest.IsolatedAsyncioTestCase):
    """TTS 中断方法的异步单元测试。"""

    async def test_cancel_only_cancels_response_in_server_commit_mode(self):
        """连接状态下只能发送 response.cancel，不能清理服务端文本缓冲。"""

        client = _FakeTtsClient()
        tts = object.__new__(AliyunRealtimeTts)
        tts._client = client
        tts._connected = True

        await tts.cancel()

        self.assertEqual(client.cancel_count, 1)

    async def test_cancel_is_noop_when_disconnected(self):
        """连接尚未建立或已关闭时，中断不应访问 SDK。"""

        client = _FakeTtsClient()
        tts = object.__new__(AliyunRealtimeTts)
        tts._client = client
        tts._connected = False

        await tts.cancel()

        self.assertEqual(client.cancel_count, 0)


if __name__ == "__main__":
    unittest.main()
