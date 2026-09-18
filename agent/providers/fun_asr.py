"""Fun-ASR 实时语音识别适配器。

DashScope ``Recognition`` 使用同步方法启动连接，并在 SDK 自己的工作线程中
触发回调；FastAPI/VoiceSession 则运行在 asyncio 事件循环中。直接在回调线程
操作 ``asyncio.Queue`` 并不安全，因此本模块通过
``loop.call_soon_threadsafe(queue.put_nowait, event)`` 跨越线程边界。

上游输入必须是 16 kHz、单声道、PCM16 小端音频。下游输出统一为
``TranscriptEvent`` 或 ``ProviderError``，Session 不需要理解供应商原始对象。
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator

import dashscope
from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult
from dashscope.common.error import InvalidParameter

from agent.events import ProviderError, TranscriptEvent


# None 是队列结束哨兵，用于终止 ASR 事件消费协程。
AsrQueueItem = TranscriptEvent | ProviderError | None


class _Callback(RecognitionCallback):
    """把 ASR SDK 工作线程中的识别回调安全传入主事件循环。

    该类只做协议转换和跨线程投递，不承担业务状态切换。是否用最终转写触发
    Agent、是否过滤重复句子，都由 ``VoiceSession`` 决定。
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[AsrQueueItem],
    ) -> None:
        """保存主事件循环和由 Session 消费的异步队列。

        Args:
            loop: 创建 Provider 时正在运行的 FastAPI 事件循环。
            queue: ASR 内部事件队列，生产者是 SDK 回调线程，消费者是 Session。
        """

        self._loop = loop
        self._queue = queue

    def _put(self, item: AsrQueueItem) -> None:
        """从任意 SDK 线程安全地安排一次队列写入。

        ``asyncio.Queue.put_nowait`` 最终仍在所属事件循环线程执行，因此不会违反
        asyncio 对线程亲和性的要求。当前队列无容量上限，不会触发 QueueFull。
        """

        self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def on_event(self, result: RecognitionResult) -> None:
        """解析一次识别回调并产生标准转写事件。

        Fun-ASR 会多次回调同一句话：用户说话过程中通常是 ``final=False`` 的
        partial，服务端断句后产生 ``final=True``。空文本和非字典结构没有业务
        价值，会被直接忽略。

        Args:
            result: DashScope SDK 提供的 ``RecognitionResult``。
        """

        sentence = result.get_sentence()
        if not isinstance(sentence, dict):
            return
        text = str(sentence.get("text") or "").strip()
        if text:
            sentence_id = sentence.get("sentence_id")
            if not isinstance(sentence_id, int):
                sentence_id = None
            self._put(
                TranscriptEvent(
                    text=text,
                    final=RecognitionResult.is_sentence_end(sentence),
                    sentence_id=sentence_id,
                )
            )

    def on_error(self, result: RecognitionResult) -> None:
        """将 SDK 错误统一转换成 ``source=asr`` 的 ProviderError。

        优先使用 SDK 的 ``message`` 属性；若当前版本没有该属性，则退回整个
        对象的字符串表示，保证前端和日志至少能看到诊断信息。
        """

        message = getattr(result, "message", None) or str(result)
        self._put(ProviderError(source="asr", message=message))

    def on_complete(self) -> None:
        """处理单次识别完成通知，但保持 Provider 事件流继续存活。

        Push-to-Talk 模式会为每次按住创建一个新的 Recognition。单次任务结束
        不等于整个浏览器会话关闭，因此不能在这里发送 ``None``，否则常驻的
        ``VoiceSession._consume_asr`` 会退出，第二次按住将再也收不到识别结果。
        Provider 真正关闭时由 :meth:`FunAsrStream.close` 发送唯一结束哨兵。
        """

        pass

    def on_close(self) -> None:
        """实现 SDK 要求的关闭回调。

        正常关闭已经由 ``on_complete`` 投递结束哨兵，因此这里不再重复投递，
        避免消费者在未来复用队列时读到多个结束标记。
        """

        pass


class FunAsrStream:
    """DashScope 回调/线程式 Recognition API 的异步桥接器。

    对 Session 暴露 ``start``、``send_audio``、``finish_utterance``、``events``
    和 ``close``。同步阻塞的启动/停止动作放入线程池；高频音频发送保留 SDK
    的直接调用，避免每个约 100 ms 音频块都产生一次线程池调度开销。
    """

    def __init__(
        self,
        *,
        api_key: str,
        workspace_id: str | None,
        model: str,
        sample_rate: int,
    ) -> None:
        """配置实时中文识别客户端，暂不建立网络连接。

        Args:
            api_key: 阿里云百炼 API Key。
            workspace_id: 可选 Workspace ID。
            model: 实时 ASR 模型名，当前为 ``qwen-audio-3.0-asr-flash-streaming``。
            sample_rate: 输入 PCM 的采样率，必须与前端实际发送值一致。

        Note:
            ``asyncio.get_running_loop`` 要求本类必须在异步上下文中创建；项目中
            它由 WebSocket 路由创建的 ``VoiceSession`` 初始化。
        """

        dashscope.api_key = api_key
        self._queue: asyncio.Queue[AsrQueueItem] = asyncio.Queue()
        self._callback = _Callback(asyncio.get_running_loop(), self._queue)
        self._model = model
        self._workspace_id = workspace_id
        self._sample_rate = sample_rate
        # Recognition 对象不能可靠地跨多轮超时后复用，因此只保存构造参数；
        # 每次按住说话时由 _new_recognition 创建全新任务。
        self._recognition: Recognition | None = None
        self._started = False

    def _new_recognition(self) -> Recognition:
        """使用固定项目参数创建一个只服务于当前按住轮次的识别任务。

        参数说明：

        * ``format="pcm"``：浏览器发送无 WAV 文件头的原始 PCM；
        * ``max_sentence_silence=800``：约 800 ms 静音后确认一个句子；
        * ``punctuation_prediction_enabled=True``：最终转写补充中文标点；
        * ``heartbeat=True``：接收服务端心跳，但它不能绕过 SDK 的 23 秒无音频
          超时，因此项目仍必须采用按住时启动、松手时关闭的生命周期。
        """

        return Recognition(
            model=self._model,
            callback=self._callback,
            format="pcm",
            sample_rate=self._sample_rate,
            workspace=self._workspace_id,
            semantic_punctuation_enabled=False,
            max_sentence_silence=800,
            punctuation_prediction_enabled=True,
            language_hints=["zh"],
            heartbeat=True,
        )

    async def start(self) -> None:
        """在线程池中启动阻塞式 ASR 会话。

        该方法是幂等的；同一次按住期间重复调用不会建立第二条连接。上一轮完成
        后再次调用会创建全新的 Recognition，避免 DashScope SDK 在 23 秒无
        音频后停止的旧对象污染下一轮。连接失败或鉴权失败会向 Session 传播。
        """

        if self._started:
            return
        recognition = self._new_recognition()
        self._recognition = recognition
        try:
            await asyncio.to_thread(recognition.start)
        except Exception:
            self._recognition = None
            raise
        self._started = True

    async def send_audio(self, chunk: bytes) -> None:
        """发送一块 16 kHz 单声道 PCM16 麦克风音频。

        Args:
            chunk: 浏览器 AudioWorklet 产生的原始二进制音频块。

        Raises:
            RuntimeError: 在 ``start`` 成功前收到音频，说明会话生命周期错误。
        """

        recognition = self._recognition
        if not self._started or recognition is None:
            raise RuntimeError("Fun-ASR stream has not started")
        recognition.send_audio_frame(chunk)

    async def finish_utterance(self) -> None:
        """结束当前按住轮次的识别连接，但保留异步事件消费者。

        正常松手、取消录音以及单轮错误都会调用本方法。引用和状态会在等待 SDK
        前先清除，防止关闭过程中迟到音频继续写入。SDK 若已经因为供应商错误
        自行停止，``stop`` 会抛出 InvalidParameter；这种情况等价于已经关闭，
        可以安全忽略。
        """

        recognition = self._recognition
        self._recognition = None
        was_started = self._started
        self._started = False
        if not was_started or recognition is None:
            return
        with contextlib.suppress(InvalidParameter):
            await asyncio.to_thread(recognition.stop)

    async def events(self) -> AsyncIterator[TranscriptEvent | ProviderError]:
        """持续产出临时转写、最终转写和供应商错误。

        Yields:
            :class:`TranscriptEvent` 或 :class:`ProviderError`。

        单次 Recognition 完成不会结束此迭代器，下一次按住仍复用同一个队列。
        只有 Provider 整体关闭时才收到 ``None`` 并返回。该迭代器应只有一个
        消费者，否则多个协程会竞争同一队列，破坏识别事件顺序。
        """

        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event

    async def close(self) -> None:
        """在线程池中停止识别会话。

        先结束可能仍在运行的当前录音任务，再发送唯一 ``None`` 哨兵终止事件
        消费者。``close`` 由 VoiceSession 幂等保护，只会在整个 WebSocket 会话
        结束时调用；普通松手只能调用 :meth:`finish_utterance`。
        """

        await self.finish_utterance()
        await self._queue.put(None)
