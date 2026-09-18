export class MicrophoneCapture {
  constructor(onAudio) {
    this.onAudio = onAudio
    this.stream = null
    this.context = null
    this.source = null
    this.worklet = null
    this.silentGain = null
    this.capturing = false
  }

  async start() {
    // Create the context synchronously from the button click call stack. If it
    // is created after awaiting the WebSocket, Chromium may keep it suspended.
    this.context = new AudioContext()
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    // 会话初始化时只申请权限和创建音频链路；真正按住按钮前禁用音轨，
    // 确保待机状态既不上传音频，也不把麦克风内容交给 AudioWorklet。
    this.stream.getTracks().forEach((track) => {
      track.enabled = false
    })
    await this.context.audioWorklet.addModule('/audio-worklet.js')
    await this.context.resume()

    this.source = this.context.createMediaStreamSource(this.stream)
    this.worklet = new AudioWorkletNode(this.context, 'pcm-capture-processor', {
      processorOptions: { targetSampleRate: 16000, chunkDuration: 0.1 },
    })
    this.silentGain = this.context.createGain()
    this.silentGain.gain.value = 0
    this.worklet.port.onmessage = (event) => {
      if (this.capturing) this.onAudio(event.data)
    }
    this.source.connect(this.worklet)
    this.worklet.connect(this.silentGain)
    this.silentGain.connect(this.context.destination)
  }

  beginCapture() {
    if (!this.stream || this.capturing) return
    this.stream.getTracks().forEach((track) => {
      track.enabled = true
    })
    this.capturing = true
  }

  endCapture() {
    this.capturing = false
    this.stream?.getTracks().forEach((track) => {
      track.enabled = false
    })
  }

  async stop() {
    this.endCapture()
    this.worklet?.disconnect()
    this.source?.disconnect()
    this.silentGain?.disconnect()
    this.stream?.getTracks().forEach((track) => track.stop())
    if (this.context && this.context.state !== 'closed') {
      await this.context.close()
    }
    this.stream = null
    this.context = null
    this.capturing = false
  }
}
