import { computed, onBeforeUnmount, ref } from 'vue'
import { MicrophoneCapture } from '../services/microphone'
import { PcmPlayer } from '../services/pcmPlayer'
import { VoiceSocket } from '../services/voiceSocket'

const STATE_LABELS = {
  disconnected: '尚未连接',
  connecting: '正在连接',
  ready: '按住按钮开始说话',
  recording: '正在聆听',
  finalizing: '正在确认语音',
  thinking: '正在思考',
  speaking: '正在回答',
  error: '发生错误',
}

export function useVoiceAgent() {
  const state = ref('disconnected')
  const partialTranscript = ref('')
  const messages = ref([])
  const error = ref('')
  const player = new PcmPlayer(24000)
  let socket = null
  let microphone = null

  const connected = computed(() => !['disconnected', 'connecting'].includes(state.value))
  const statusLabel = computed(() => STATE_LABELS[state.value] || state.value)

  function handleEvent(event) {
    switch (event.type) {
      case 'session.ready':
        // 等待后端随后发送 state.changed=ready；避免模型连接尚未完成时允许录音。
        break
      case 'state.changed':
        state.value = event.state
        break
      case 'stt.partial':
        partialTranscript.value = event.text
        break
      case 'stt.final':
        partialTranscript.value = ''
        messages.value.push({ role: 'user', text: event.text })
        break
      case 'utterance.started':
        state.value = 'recording'
        break
      case 'utterance.committing':
        state.value = 'finalizing'
        break
      case 'utterance.cancelled':
      case 'utterance.empty':
        partialTranscript.value = ''
        state.value = 'ready'
        break
      case 'agent.started':
        messages.value.push({ role: 'assistant', text: '' })
        break
      case 'agent.delta': {
        const last = messages.value.at(-1)
        if (last?.role === 'assistant') last.text += event.text
        break
      }
      case 'playback.clear':
        player.clear()
        break
      case 'error':
        microphone?.endCapture()
        error.value = `${event.source}: ${event.message}`
        state.value = 'error'
        break
    }
  }

  async function start() {
    if (connected.value || state.value === 'connecting') return
    state.value = 'connecting'
    error.value = ''
    await player.unlock()
    socket = new VoiceSocket({
      onEvent: handleEvent,
      onAudio: (audio) => player.enqueue(audio),
      onClose: () => {
        if (state.value !== 'disconnected') state.value = 'disconnected'
      },
    })
    microphone = new MicrophoneCapture((audio) => socket.sendAudio(audio))
    try {
      // Start both immediately from the user gesture. Audio produced before
      // the socket opens is safely ignored by VoiceSocket.sendAudio().
      await Promise.all([socket.connect(), microphone.start()])
    } catch (cause) {
      error.value = cause.message || String(cause)
      state.value = 'error'
      await stop()
    }
  }

  async function interrupt() {
    microphone?.endCapture()
    player.clear()
    socket?.send('interrupt')
  }

  function beginUtterance() {
    if (!socket || !microphone) return
    if (!['ready', 'thinking', 'speaking'].includes(state.value)) return
    error.value = ''
    partialTranscript.value = ''
    player.clear()
    // 控制帧和后续二进制帧共用一个 WebSocket，先发送 start 可保证后端先
    // 建立录音轮次，再接收麦克风音频。
    socket.send('utterance.start')
    microphone.beginCapture()
    state.value = 'recording'
  }

  function commitUtterance() {
    if (state.value !== 'recording') return
    microphone?.endCapture()
    socket?.send('utterance.commit')
    state.value = 'finalizing'
  }

  function cancelUtterance() {
    if (state.value !== 'recording') return
    microphone?.endCapture()
    socket?.send('utterance.cancel')
    partialTranscript.value = ''
    state.value = 'ready'
  }

  async function stop() {
    microphone?.endCapture()
    await microphone?.stop()
    microphone = null
    socket?.close()
    socket = null
    player.clear()
    state.value = 'disconnected'
    partialTranscript.value = ''
  }

  onBeforeUnmount(async () => {
    await stop()
    await player.close()
  })

  return {
    state,
    statusLabel,
    connected,
    partialTranscript,
    messages,
    error,
    start,
    stop,
    interrupt,
    beginUtterance,
    commitUtterance,
    cancelUtterance,
  }
}
