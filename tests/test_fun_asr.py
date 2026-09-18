"""验证 Fun-ASR 在 Push-to-Talk 模式下的单轮连接生命周期。"""

import unittest
from unittest.mock import patch

from agent.providers.fun_asr import FunAsrStream


class _FakeRecognition:
    """模拟 DashScope Recognition，并记录启动和停止次数。"""

    instances: list["_FakeRecognition"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.start_count = 0
        self.stop_count = 0
        self.__class__.instances.append(self)

    def start(self) -> None:
        """记录一次底层识别请求启动。"""

        self.start_count += 1

    def stop(self) -> None:
        """记录一次底层识别请求停止。"""

        self.stop_count += 1

    def send_audio_frame(self, chunk: bytes) -> None:
        """提供 Provider 测试所需的最小音频接口。"""

        self.last_chunk = chunk


class FunAsrStreamLifecycleTests(unittest.IsolatedAsyncioTestCase):
    """确保每次按住使用新 Recognition，待机时不保留旧任务。"""

    async def asyncSetUp(self) -> None:
        """清空类级实例记录，避免测试之间相互影响。"""

        _FakeRecognition.instances.clear()

    async def test_new_recognition_is_created_for_each_utterance(self):
        """结束第一轮后再次启动，必须构造新的 Recognition 对象。"""

        with patch("agent.providers.fun_asr.Recognition", _FakeRecognition):
            provider = FunAsrStream(
                api_key="test-key",
                workspace_id="workspace",
                model="qwen-audio-3.0-asr-flash-streaming",
                sample_rate=16_000,
            )

            # 只构造 Provider 不应启动 ASR，长时间待机也就不存在 23 秒超时。
            self.assertEqual(_FakeRecognition.instances, [])
            await provider.start()
            first = _FakeRecognition.instances[0]
            await provider.finish_utterance()
            await provider.start()
            second = _FakeRecognition.instances[1]
            await provider.finish_utterance()
            await provider.close()

        self.assertIsNot(first, second)
        self.assertEqual(first.start_count, 1)
        self.assertEqual(first.stop_count, 1)
        self.assertEqual(second.start_count, 1)
        self.assertEqual(second.stop_count, 1)

    async def test_single_completion_does_not_end_provider_event_stream(self):
        """一轮 on_complete 不能投递结束哨兵，否则第二轮事件将无人消费。"""

        with patch("agent.providers.fun_asr.Recognition", _FakeRecognition):
            provider = FunAsrStream(
                api_key="test-key",
                workspace_id=None,
                model="qwen-audio-3.0-asr-flash",
                sample_rate=16_000,
            )
            provider._callback.on_complete()

            self.assertTrue(provider._queue.empty())
            await provider.close()

            event_stream = provider.events()
            with self.assertRaises(StopAsyncIteration):
                await anext(event_stream)


if __name__ == "__main__":
    unittest.main()
