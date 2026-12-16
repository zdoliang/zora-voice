"""验证 VoiceSession 的 Push-to-Talk 录音边界和提交语义。"""

import asyncio
import contextlib
import unittest
from unittest.mock import patch

from agent.events import ProviderError, TranscriptEvent
from agent.session import VoiceSession


class _FakeAsr:
    """提供可预置识别事件、并记录后端实际发送的音频。"""

    def __init__(
        self,
        events: list[TranscriptEvent | ProviderError] | None = None,
    ) -> None:
        self._events = events or []
        self.audio_chunks: list[bytes] = []
        self.start_count = 0
        self.finish_count = 0
        self.active = False

    async def start(self) -> None:
        """模拟为当前按住轮次建立一个 ASR 任务。"""

        if self.active:
            return
        self.active = True
        self.start_count += 1

    async def finish_utterance(self) -> None:
        """只在任务确实活动时记录一次单轮关闭。"""

        if not self.active:
            return
        self.active = False
        self.finish_count += 1

    async def events(self):
        """依次产生测试指定的 partial/final，随后正常结束事件流。"""

        for event in self._events:
            yield event

    async def send_audio(self, chunk: bytes) -> None:
        """保存音频，供断言待机音频门控和松手静音收尾。"""

        self.audio_chunks.append(chunk)


class _FakeAgent:
    """记录 Agent 输入，并返回一个最小流式回答。"""

    def __init__(self) -> None:
        self.transcripts: list[str] = []

    async def stream(self, transcript: str):
        """记录完整用户转写，模拟产生一个回答文本增量。"""

        self.transcripts.append(transcript)
        yield "收到"


class _FakeTts:
    """记录 Agent 流式回答传给 TTS 的文本及提交次数。"""

    def __init__(self) -> None:
        self.text_parts: list[str] = []
        self.commit_count = 0
        self.cancel_count = 0
        self.reconnect_count = 0

    async def reconnect(self) -> None:
        """模拟中断后的 TTS 会话重建。"""

        self.reconnect_count += 1

    async def append_text(self, text: str) -> None:
        """保存一个 LLM 输出分片。"""

        self.text_parts.append(text)

    async def commit(self) -> None:
        """记录本轮文本已经完整提交给 TTS。"""

        self.commit_count += 1

    async def cancel(self) -> None:
        """记录用户打断旧回答。"""

        self.cancel_count += 1


def _make_session(
    asr_events: list[TranscriptEvent | ProviderError] | None = None,
) -> VoiceSession:
    """绕过外部 SDK 构造函数，创建只包含状态机依赖的轻量测试会话。"""

    session = object.__new__(VoiceSession)
    session._asr = _FakeAsr(asr_events)
    session._agent = _FakeAgent()
    session._tts = _FakeTts()
    session._outgoing = asyncio.Queue()
    session._tasks = []
    session._turn_task = None
    session._utterance_active = False
    session._utterance_commit_requested = False
    session._utterance_final_parts = []
    session._utterance_final_ids = set()
    session._utterance_partial = ""
    session._utterance_audio_since_final = False
    session._utterance_flush_task = None
    session._tts_pending = False
    session._tts_discard_until_started = False
    session._closed = False
    return session


def _json_events(session: VoiceSession) -> list[dict]:
    """取出当前发送队列中的 JSON 事件，不等待未产生的新事件。"""

    events = []
    while not session._outgoing.empty():
        item = session._outgoing.get_nowait()
        if isinstance(item, dict):
            events.append(item)
    return events


class VoiceSessionPushToTalkTests(unittest.IsolatedAsyncioTestCase):
    """覆盖按下、实时识别、松手提交和末尾 partial 兜底。"""

    async def test_audio_is_sent_only_while_button_is_held(self):
        """待机和松手后的迟到音频不能进入 Fun-ASR。"""

        session = _make_session()

        await session.receive_audio(b"before")
        await session.begin_utterance()
        await session.receive_audio(b"during")
        await session.cancel_utterance()
        await session.receive_audio(b"after")

        self.assertEqual(session._asr.audio_chunks, [b"during"])
        self.assertEqual(session._asr.start_count, 1)
        self.assertEqual(session._asr.finish_count, 1)

    async def test_multiple_finals_are_combined_and_submitted_once_on_release(self):
        """长按中的多个 VAD final 只在松手后触发一次 Agent。"""

        session = _make_session(
            [
                TranscriptEvent(text="帮我查一下", final=True, sentence_id=1),
                TranscriptEvent(text="今天北京天气", final=True, sentence_id=2),
                # 重复 sentence_id 模拟供应商重复回调，不能重复拼接文本。
                TranscriptEvent(text="今天北京天气", final=True, sentence_id=2),
            ]
        )
        await session.begin_utterance()

        await session._consume_asr()

        self.assertEqual(session._agent.transcripts, [])
        self.assertEqual(session._utterance_text(), "帮我查一下今天北京天气")

        await session.commit_utterance()
        if session._turn_task:
            await session._turn_task

        self.assertEqual(session._agent.transcripts, ["帮我查一下今天北京天气"])
        self.assertEqual(session._tts.text_parts, ["收到"])
        self.assertEqual(session._tts.commit_count, 1)
        self.assertEqual(session._asr.finish_count, 1)
        final_events = [
            event for event in _json_events(session) if event["type"] == "stt.final"
        ]
        self.assertEqual(
            final_events,
            [{"type": "stt.final", "text": "帮我查一下今天北京天气"}],
        )

    async def test_release_uses_last_partial_when_asr_final_is_late(self):
        """说话较快且末尾 final 未及时返回时，静音收尾后使用 partial 兜底。"""

        session = _make_session()
        await session.begin_utterance()
        session._utterance_partial = "快速说完的问题"
        session._utterance_audio_since_final = True

        # 将生产配置中的 900 ms 静音压缩为 1 ms，使测试快速完成；状态机路径
        # 与真实运行完全相同，仍会向 ASR 发送一块全零 PCM 并等待兜底提交。
        with (
            patch("agent.session.ASR_PTT_CHUNK_MS", 1),
            patch("agent.session.ASR_PTT_SILENCE_MS", 1),
            patch("agent.session.ASR_PTT_FINAL_WAIT_SECONDS", 0),
        ):
            await session.commit_utterance()
            flush_task = session._utterance_flush_task
            self.assertIsNotNone(flush_task)
            await flush_task

        if session._turn_task:
            await session._turn_task

        self.assertEqual(session._agent.transcripts, ["快速说完的问题"])
        self.assertEqual(len(session._asr.audio_chunks), 1)
        self.assertTrue(all(byte == 0 for byte in session._asr.audio_chunks[0]))
        self.assertEqual(session._asr.finish_count, 1)

    async def test_each_press_starts_a_fresh_asr_utterance(self):
        """取消上一轮后再次按住，必须启动新的 ASR 任务而不是复用旧连接。"""

        session = _make_session()

        self.assertEqual(session._asr.start_count, 0)
        await session.begin_utterance()
        await session.cancel_utterance()
        await session.begin_utterance()
        await session.cancel_utterance()

        self.assertEqual(session._asr.start_count, 2)
        self.assertEqual(session._asr.finish_count, 2)

    async def test_interrupt_reconnects_tts_for_following_turns(self):
        """中断已有 TTS 回答后应重建会话，后续轮次仍可继续合成语音。"""

        session = _make_session()
        session._tts_pending = True

        await session.interrupt()

        self.assertEqual(session._tts.cancel_count, 1)
        self.assertEqual(session._tts.reconnect_count, 1)
        self.assertEqual(len(session._tasks), 1)
        self.assertTrue(session._tts_discard_until_started)
        for task in session._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def test_asr_error_returns_to_ready_for_retry(self):
        """单轮 ASR 失败后应释放任务并恢复 ready，不能永久禁用录音按钮。"""

        session = _make_session(
            [ProviderError(source="asr", message="request timeout after 23 seconds")]
        )
        await session.begin_utterance()

        await session._consume_asr()

        events = _json_events(session)
        self.assertFalse(session._utterance_active)
        self.assertEqual(session._asr.finish_count, 1)
        self.assertIn(
            {
                "type": "error",
                "source": "asr",
                "message": "request timeout after 23 seconds",
            },
            events,
        )
        self.assertEqual(events[-1], {"type": "state.changed", "state": "ready"})


if __name__ == "__main__":
    unittest.main()
