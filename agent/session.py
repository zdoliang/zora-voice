"""单个 VoiceAgent WebSocket 会话的核心编排器。

``VoiceSession`` 把三明治架构的三个阶段组织成可并发工作的流式流水线：

* 浏览器按住按钮期间才把二进制音频送入 Fun-ASR；
* 松手后合并本轮 ASR final 文本，再触发一次 LangChain/DeepSeek Agent；
* Agent 文本增量同时发往浏览器和 Qwen TTS；
* TTS PCM 音频分片重新通过同一 WebSocket 返回浏览器。

Session 还负责跨阶段的控制语义：新一句话到达时取消旧轮次、用户主动打断时清空
TTS 与前端播放队列、连接断开时按依赖顺序释放模型和后台任务。Provider 只关心
单一模型协议，Session 才是整个实时对话的状态机。
"""

import asyncio
import contextlib
import logging
from typing import Any

from fastapi import WebSocket

from agent.config import (
    ASR_MODEL,
    ASR_PTT_CHUNK_MS,
    ASR_PTT_FINAL_WAIT_SECONDS,
    ASR_PTT_SILENCE_MS,
    ASR_SAMPLE_RATE,
    TTS_MODEL,
    TTS_VOICE,
    Settings,
)
from agent.events import ProviderError, TranscriptEvent, TtsEvent, wire_event
from agent.llm_agent import DeepSeekVoiceAgent
from agent.providers.aliyun_tts import AliyunRealtimeTts
from agent.providers.fun_asr import FunAsrStream


logger = logging.getLogger("voice_agent.session")


class VoiceSession:
    """管理一条用户连接及其完整的实时语音处理生命周期。

    常驻并发任务共三个：WebSocket 发送循环、ASR 事件消费、TTS 事件消费。
    ``_turn_task`` 则是随每次 Push-to-Talk 提交创建和取消的短生命周期 Agent 任务。
    这种拆分确保上一轮回答可以被取消；TTS 长连接继续复用，而 ASR 只在用户
    按住期间建立单轮任务，避免 SDK 的 23 秒无音频超时。
    """

    def __init__(self, websocket: WebSocket, settings: Settings) -> None:
        """为当前连接创建三个模型客户端和内部异步状态。

        Args:
            websocket: 已由 FastAPI 接受的浏览器 WebSocket。
            settings: 已验证的私密配置对象。

        初始化阶段只构造对象，不执行完整启动流程；TTS 网络连接在
        :meth:`start` 建立，ASR 则延迟到用户每次按下按钮时建立。DeepSeek
        客户端也按 LangChain 的延迟请求模式工作，直到第一轮文本进入才访问
        模型接口。
        """

        self._websocket = websocket
        self._settings = settings
        # ASR 与 TTS 属于同一 DashScope 账号，因此复用一个解密后的 Key；Key
        # 只保存在 Provider 客户端内部，不会写入 WebSocket 事件。
        dashscope_key = settings.dashscope_api_key.get_secret_value()
        self._asr = FunAsrStream(
            api_key=dashscope_key,
            workspace_id=settings.dashscope_workspace_id,
            model=ASR_MODEL,
            sample_rate=ASR_SAMPLE_RATE,
        )
        self._tts = AliyunRealtimeTts(
            api_key=dashscope_key,
            workspace_id=settings.dashscope_workspace_id,
            model=TTS_MODEL,
            voice=TTS_VOICE,
        )
        self._agent = DeepSeekVoiceAgent(
            api_key=settings.deepseek_api_key.get_secret_value(),
        )
        # 所有 JSON 事件和二进制音频先进入同一队列，再由唯一发送协程写入
        # WebSocket。这避免 _consume_asr、_run_turn、_consume_tts 三个协程
        # 同时写连接，并保留诸如 tts.started → audio → tts.finished 的顺序。
        self._outgoing: asyncio.Queue[dict[str, Any] | bytes | None] = (
            asyncio.Queue()
        )
        # _tasks[0] 固定为发送循环，后续元素是 ASR/TTS 消费者。close 会依赖这个
        # 位置约定，让发送循环最后停止并排空此前已经入队的事件。
        self._tasks: list[asyncio.Task] = []
        self._turn_task: asyncio.Task | None = None
        # Push-to-Talk 一次按下到松开构成一个 utterance。按住期间允许 ASR 产生
        # 多个 final，但它们只会被缓存，直到 utterance.commit 才触发一次 Agent。
        self._utterance_active = False
        self._utterance_commit_requested = False
        self._utterance_final_parts: list[str] = []
        self._utterance_final_ids: set[int] = set()
        self._utterance_partial = ""
        # 即使最近还没有 partial 回调，只要 final 之后又发送过音频，就必须在
        # 松手时等待 ASR 处理，不能错误地立即提交旧 final。
        self._utterance_audio_since_final = False
        self._utterance_flush_task: asyncio.Task | None = None
        # 标记是否已向 TTS 追加当前轮次文本。只有 True 时才需要发送 cancel，
        # 避免无回答状态下调用供应商取消接口。
        self._tts_pending = False
        # 中断后丢弃供应商回调队列中属于上一轮的音频和结束事件，直到新响应开始。
        self._tts_discard_until_started = False
        # close 可能同时从 WebSocket finally 和异常清理路径调用，使用此标记幂等。
        self._closed = False

    async def start(self) -> None:
        """启动发送循环、TTS 长连接以及 ASR/TTS 事件消费任务。

        启动顺序经过刻意安排：

        1. 先创建发送循环，使后续任何状态事件都有消费者；
        2. 建立会话级 TTS 长连接；ASR 此时不启动，避免待机 23 秒超时；
        3. TTS 连接成功后告诉前端输入、输出音频格式；
        4. 创建两个 Provider 消费任务；
        5. 最后切换为 ``ready``，允许用户按住说话。

        Raises:
            Exception: TTS 连接失败时向上传播，由 WebSocket 路由记录并关闭
                已成功创建的其他资源。ASR 建连失败在单次按住流程中可恢复。
        """

        # 必须先启动发送循环，后续产生的 ready 等事件才有消费者。
        self._tasks.append(asyncio.create_task(self._send_loop()))
        # Fun-ASR SDK 启动后连续 23 秒收不到音频会主动停止。Push-to-Talk 待机
        # 本来就没有音频，因此这里只连接 TTS，ASR 留到 begin_utterance 启动。
        await self._tts.connect()
        # session.ready 中的格式也是前后端协议契约。修改采样率时必须同步修改
        # config.py、Provider AudioFormat 和前端音频处理代码。必须等 Provider
        # TTS 连通且 ASR 消费者准备好后再发送，避免前端过早允许录音。
        await self._send(
            wire_event(
                "session.ready",
                input_audio={"encoding": "pcm_s16le", "sample_rate": 16000},
                output_audio={"encoding": "pcm_s16le", "sample_rate": 24000},
            )
        )
        self._tasks.extend(
            [
                asyncio.create_task(self._consume_asr()),
                asyncio.create_task(self._consume_tts()),
            ]
        )
        await self._send(wire_event("state.changed", state="ready"))

    async def receive_audio(self, chunk: bytes) -> None:
        """将浏览器上传的 PCM 音频转发到实时 ASR。（STT）

        Args:
            chunk: 16 kHz、单声道、PCM16 小端二进制分片，通常约 100 ms。

        空字节不会发送。该方法不缓存和重编码音频，减少实时链路中的复制与
        延迟；格式正确性由浏览器 AudioWorklet 和协议共同保证。
        """

        # 即使浏览器出现迟到音频，未处于按住状态时也不会送入 ASR。
        if chunk and self._utterance_active:
            self._utterance_audio_since_final = True
            await self._asr.send_audio(chunk)

    async def begin_utterance(self) -> None:
        """开始一轮按住说话，并打断仍在进行的旧回答。

        重复的 pointerdown 不会重置正在录制的内容。若上一轮仍在 finalizing，
        新一轮开始会取消它的静音收尾任务并丢弃尚未提交的临时文本。
        """

        if self._utterance_active:
            return
        await self.interrupt()
        self._utterance_commit_requested = False
        await self._cancel_utterance_flush()
        # 处理极端情况下上一轮 finalizing 尚未结束、用户又发来 start 的场景。
        # 先释放旧 Recognition，再为本轮创建全新任务，不能复用可能已超时的对象。
        await self._asr.finish_utterance()
        self._reset_utterance_buffer()
        try:
            await self._asr.start()
        except Exception as exc:
            logger.exception("Failed to start Push-to-Talk ASR utterance")
            await self._recover_asr_error(str(exc))
            return
        self._utterance_active = True
        await self._send(wire_event("utterance.started"))
        await self._send(wire_event("state.changed", state="recording"))

    async def commit_utterance(self) -> None:
        """处理松手提交，并等待 Fun-ASR 确认最后一段识别结果。

        Fun-ASR 当前 SDK 没有可在长连接内逐轮调用的 manual commit，因此这里
        采用应用层提交：停止接受真实音频，设置提交标志，再补充与 VAD 阈值匹配
        的静音。若按住期间已经完整断句且没有 partial，则可立即提交。
        """

        if not self._utterance_active:
            return
        self._utterance_active = False
        self._utterance_commit_requested = True
        await self._send(wire_event("utterance.committing"))
        await self._send(wire_event("state.changed", state="finalizing"))

        if (
            self._utterance_final_parts
            and not self._utterance_partial
            and not self._utterance_audio_since_final
        ):
            await self._finalize_utterance()
            return
        self._utterance_flush_task = asyncio.create_task(
            self._flush_utterance_end()
        )

    async def cancel_utterance(self) -> None:
        """取消当前按住输入，不向 Agent 提交任何临时识别文本。"""

        self._utterance_active = False
        self._utterance_commit_requested = False
        await self._cancel_utterance_flush()
        await self._asr.finish_utterance()
        self._reset_utterance_buffer()
        await self._send(wire_event("stt.partial", text=""))
        await self._send(wire_event("utterance.cancelled"))
        await self._send(wire_event("state.changed", state="ready"))

    def _reset_utterance_buffer(self) -> None:
        """清空一次 Push-to-Talk 录音所积累的识别状态。"""

        self._utterance_final_parts.clear()
        self._utterance_final_ids.clear()
        self._utterance_partial = ""
        self._utterance_audio_since_final = False

    def _utterance_text(self, *, include_partial: bool = True) -> str:
        """按原顺序合并已确认句子和可选的最后临时文本。"""

        parts = list(self._utterance_final_parts)
        partial = self._utterance_partial.strip()
        if include_partial and partial and (not parts or parts[-1] != partial):
            parts.append(partial)
        return "".join(parts).strip()

    async def _cancel_utterance_flush(self) -> None:
        """取消松手后的静音收尾任务，且不会让任务取消自身。"""

        task = self._utterance_flush_task
        self._utterance_flush_task = None
        if task is None or task.done() or task is asyncio.current_task():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _flush_utterance_end(self) -> None:
        """按真实时间补充静音，等待 VAD final；超时后使用最后 partial 兜底。"""

        bytes_per_chunk = ASR_SAMPLE_RATE * 2 * ASR_PTT_CHUNK_MS // 1000
        silence_chunk = bytes(bytes_per_chunk)
        chunk_count = max(1, ASR_PTT_SILENCE_MS // ASR_PTT_CHUNK_MS)
        try:
            for _ in range(chunk_count):
                if not self._utterance_commit_requested:
                    return
                await self._asr.send_audio(silence_chunk)
                await asyncio.sleep(ASR_PTT_CHUNK_MS / 1000)
            await asyncio.sleep(ASR_PTT_FINAL_WAIT_SECONDS)
            if self._utterance_commit_requested:
                await self._finalize_utterance(include_partial=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed to finalize Push-to-Talk ASR utterance")
            if self._utterance_commit_requested:
                await self._finalize_utterance(include_partial=True)
        finally:
            if self._utterance_flush_task is asyncio.current_task():
                self._utterance_flush_task = None

    async def _finalize_utterance(self, *, include_partial: bool = False) -> None:
        """将一次按住期间的识别片段合并为唯一用户消息并启动 Agent。"""

        if not self._utterance_commit_requested:
            return
        await self._cancel_utterance_flush()
        # final 已经入队后即可关闭当前 Recognition。下一次按下会创建新对象，
        # 待机期间不会再保留一个必然在 23 秒后超时的 ASR 请求。
        await self._asr.finish_utterance()
        transcript = self._utterance_text(include_partial=include_partial)
        self._utterance_commit_requested = False
        self._utterance_active = False
        self._reset_utterance_buffer()
        await self._send(wire_event("stt.partial", text=""))

        if not transcript:
            await self._send(wire_event("utterance.empty"))
            await self._send(wire_event("state.changed", state="ready"))
            return

        await self._send(wire_event("stt.final", text=transcript))
        await self._send(wire_event("utterance.committed"))
        self._turn_task = asyncio.create_task(self._run_turn(transcript))

    async def interrupt(self) -> None:
        """取消当前回答、停止 TTS，并清空浏览器播放队列。

        中断可能来自独立控制命令，也可能来自用户在旧回答尚未结束时再次按住
        说话按钮。新录音会先完成中断，再建立新的 utterance 缓冲区。
        操作顺序非常重要：先取消并等待 Agent 任务，阻止继续追加文本；再取消
        TTS 服务端输出；最后通知浏览器丢弃已经收到但尚未播放的 PCM。

        方法在当前没有回答时同样安全，仍会发送 ``playback.clear`` 和
        ``state=ready``，使前后端状态重新对齐。
        """

        task = self._turn_task
        self._turn_task = None
        if task and not task.done():
            # 等待取消真正完成，避免旧轮次继续向 TTS 追加迟到文本。
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._tts_pending:
            # TTS cancel 只能阻止后续服务端音频；已经发到浏览器的分片必须依靠
            # playback.clear 清理，两端操作缺一不可。
            await self._tts.cancel()
            self._tts_pending = False
            self._tts_discard_until_started = True
            await self._tts.reconnect()
            self._tasks.append(asyncio.create_task(self._consume_tts()))
        await self._send(wire_event("playback.clear"))
        await self._send(wire_event("state.changed", state="ready"))

    async def _consume_asr(self) -> None:
        """消费 ASR 事件，并缓存当前 Push-to-Talk 轮次的转写。

        partial 只用于前端实时字幕。服务端 VAD 在一次长按中可能因为自然停顿
        产生多个 final，这些片段也只会进入 ``_utterance_final_parts``，不会直接
        启动 Agent。只有前端已经发送 ``utterance.commit`` 后，最终片段到达
        才会调用 :meth:`_finalize_utterance`，从而保证一次按下/松开只对应一条
        用户消息和一次 Agent 推理。
        """

        async for event in self._asr.events():
            if isinstance(event, ProviderError):
                await self._provider_error(event)
                continue
            # Push-to-Talk 之外到达的迟到回调不属于任何可提交轮次。
            if not self._utterance_active and not self._utterance_commit_requested:
                continue
            if event.final:
                # 优先使用 sentence_id 去重；旧 SDK 没有编号时退回相邻文本去重。
                if event.sentence_id is not None:
                    if event.sentence_id in self._utterance_final_ids:
                        continue
                    self._utterance_final_ids.add(event.sentence_id)
                elif (
                    self._utterance_final_parts
                    and self._utterance_final_parts[-1] == event.text
                ):
                    continue
                self._utterance_final_parts.append(event.text)
                self._utterance_partial = ""
                self._utterance_audio_since_final = False
                await self._send(
                    wire_event("stt.partial", text=self._utterance_text())
                )
                if self._utterance_commit_requested:
                    await self._finalize_utterance()
            else:
                self._utterance_partial = event.text
                await self._send(
                    wire_event("stt.partial", text=self._utterance_text())
                )

    async def _run_turn(self, transcript: str) -> None:
        """运行一轮文本 Agent，并把增量同步送往前端与 TTS。

        Args:
            transcript: Fun-ASR 已确认的最终用户文本。

        ``response_text`` 用于累积完整回答并在 ``agent.finished`` 事件中返回；
        与此同时，每个增量会立刻发送 ``agent.delta`` 并调用 ``append_text``，
        因而文本展示、LLM 后续生成和语音合成能够重叠执行。

        正常结束时调用 TTS commit。取消异常需要向上重新抛出，以便 interrupt
        确认任务已经结束；其他异常则记录完整堆栈，并向前端报告简短错误。
        """

        response_text = ""
        try:
            await self._send(wire_event("agent.started"))
            await self._send(wire_event("state.changed", state="thinking"))
            async for text in self._agent.stream(transcript): # 采用流水输出的方式来执行Agent
                response_text += text
                await self._send(wire_event("agent.delta", text=text))
                # LLM 不必生成完整回答，TTS 可立即消费当前文本分片。
                self._tts_pending = True
                await self._tts.append_text(text)
            # commit 表示这一轮不再有新文本，但 TTS 音频可能仍在生成；真正的
            # speaking → ready 切换由 _consume_tts 收到 finished 后完成。
            await self._tts.commit()
            await self._send(wire_event("agent.finished", text=response_text))
        except asyncio.CancelledError:
            # 取消属于正常控制流程，必须继续向上传播而不是当作错误吞掉。
            raise
        except Exception as exc:
            logger.exception("Agent turn failed")
            await self._send(wire_event("error", source="agent", message=str(exc)))
            await self._send(wire_event("state.changed", state="ready"))

    async def _consume_tts(self) -> None:
        """消费 TTS 状态与音频，并转换为前端协议。

        状态映射如下：

        * ``started``：发送 ``tts.started``，会话进入 speaking；
        * ``audio``：直接发送 24 kHz PCM16 二进制帧；
        * ``finished``：清除 pending 标记，会话重新进入 ready；
        * ``ProviderError``：统一交给 ``_provider_error``。

        音频不会经过 JSON/Base64 二次包装，因此前端必须根据 WebSocket 帧类型
        区分事件和音频。
        """

        async for event in self._tts.events():
            if isinstance(event, ProviderError):
                await self._provider_error(event)
                continue
            elif isinstance(event, TtsEvent):
                if event.type == "started":
                    self._tts_discard_until_started = False
                    await self._send(wire_event("tts.started"))
                    await self._send(wire_event("state.changed", state="speaking"))
                elif event.type == "audio" and event.audio:
                    if self._tts_discard_until_started:
                        continue
                    # PCM 音频保持二进制发送，避免 Base64 增加带宽和解码开销。
                    await self._send(event.audio)
                elif event.type == "finished":
                    if self._tts_discard_until_started:
                        continue
                    self._tts_pending = False
                    await self._send(wire_event("tts.finished"))
                    await self._send(wire_event("state.changed", state="ready"))

    async def _provider_error(self, error: ProviderError) -> None:
        """统一向浏览器报告 ASR/TTS 供应商错误。

        Args:
            error: 已携带 ``asr`` 或 ``tts`` 来源的标准错误。

        ASR 现在是每次按住独立创建的单轮任务，因此单轮错误会关闭当前任务、
        清空临时转写并恢复 ``ready``，用户可以再次按住重试。TTS 仍是会话级
        长连接，其错误会保持 ``error``，需要重新建立整个语音会话。
        """

        logger.error("Provider failed: source=%s message=%s", error.source, error.message)
        if error.source == "asr":
            await self._recover_asr_error(error.message)
            return
        await self._send(
            wire_event("error", source=error.source, message=error.message)
        )
        await self._send(wire_event("state.changed", state="error"))

    async def _recover_asr_error(self, message: str) -> None:
        """结束失败的单轮 ASR，并恢复成允许再次按住的状态。

        错误事件仍会保留在前端供用户查看，但随后发送 ``state=ready``，因此按钮
        不会永久禁用。下一次按住会创建新的 Recognition，而不是继续向已经由
        DashScope 停止的旧任务发送音频。
        """

        self._utterance_active = False
        self._utterance_commit_requested = False
        await self._cancel_utterance_flush()
        await self._asr.finish_utterance()
        self._reset_utterance_buffer()
        await self._send(wire_event("stt.partial", text=""))
        await self._send(wire_event("error", source="asr", message=message))
        await self._send(wire_event("state.changed", state="ready"))

    async def _send(self, item: dict[str, Any] | bytes) -> None:
        """将待发送内容入队，由唯一发送协程串行写入 WebSocket。

        Args:
            item: JSON 可序列化事件字典，或无需编码的 PCM 音频字节。

        本方法本身不进行网络 I/O，因此模型消费协程不会被浏览器短暂的发送延迟
        直接阻塞；背压目前依赖无界队列，生产环境应增加容量和慢客户端策略。
        """

        await self._outgoing.put(item)

    async def _send_loop(self) -> None:
        """按入队顺序发送 JSON 事件和 PCM 音频。

        ``bytes`` 使用 ``send_bytes``，普通字典使用 ``send_json``。``None`` 是
        仅供内部关闭使用的哨兵，不会发送到浏览器。这个协程是唯一 WebSocket
        写入者，从结构上避免并发 send 导致协议错误或消息交错。
        """

        while True:
            item = await self._outgoing.get()
            if item is None:
                return
            if isinstance(item, bytes):
                await self._websocket.send_bytes(item)
            else:
                await self._websocket.send_json(item)

    async def close(self) -> None:
        """幂等关闭模型连接、后台任务和发送循环。

        清理顺序：

        1. 标记会话关闭并取消当前 Agent 轮次；
        2. 取消 ASR/TTS 消费任务，防止继续生产前端事件；
        3. 并发关闭 ASR 与 TTS 外部连接，且单方失败不阻止另一方释放；
        4. 等待已取消的消费任务退出；
        5. 向发送队列写入 ``None``，让发送循环处理完已有消息后退出；
        6. 最后等待发送任务完成。

        ``return_exceptions=True`` 和 ``contextlib.suppress`` 用于清理阶段的最佳
        努力释放；不能让一个资源的关闭异常阻止其他资源被回收。
        """

        if self._closed:
            return
        self._closed = True
        self._utterance_active = False
        self._utterance_commit_requested = False
        await self._cancel_utterance_flush()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        # 第一个常驻任务是发送循环，需要等模型消费任务结束后再停。
        for task in self._tasks[1:]:
            task.cancel()
        await asyncio.gather(
            self._asr.close(),
            self._tts.close(),
            return_exceptions=True,
        )
        for task in self._tasks[1:]:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        # 最后放入发送哨兵，确保此前排队的事件能够按序处理。
        await self._outgoing.put(None)
        if self._tasks:
            with contextlib.suppress(asyncio.CancelledError, RuntimeError):
                await self._tasks[0]
