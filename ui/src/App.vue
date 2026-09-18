<script setup>
import ConversationPanel from './components/ConversationPanel.vue'
import StatusIndicator from './components/StatusIndicator.vue'
import VoiceControls from './components/VoiceControls.vue'
import { useVoiceAgent } from './composables/useVoiceAgent'

const voice = useVoiceAgent()
</script>

<template>
  <main class="shell">
    <header class="topbar">
      <div class="brand">
        <img class="brand__logo" src="/z-logo.svg" alt="ZoraVoice" />
        <span class="brand__divider" aria-hidden="true"></span>
        <span class="brand__product">ZoraVoice</span>
      </div>
      <StatusIndicator :state="voice.state.value" :label="voice.statusLabel.value" />
    </header>

    <section class="hero">
      <div class="hero__content">
        <p class="eyebrow">STREAMING VOICE AGENT</p>
        <h1>开口即聊，<br /><em>智能随行。</em></h1>
        <p class="hero__subtitle">
          面向自然对话打造的实时语音助手，让每一次交流都更流畅、更接近真人。
        </p>
        <div class="model-list" aria-label="语音助手技术模型">
          <span>Fun-ASR</span>
          <i aria-hidden="true"></i>
          <span>DeepSeek V4 Flash</span>
          <i aria-hidden="true"></i>
          <span>Qwen 双向 TTS</span>
        </div>
      </div>

      <div class="voice-visual" aria-hidden="true">
        <div class="voice-visual__halo"></div>
        <div class="voice-visual__core">
          <span v-for="index in 9" :key="index"></span>
        </div>
        <p>REAL-TIME</p>
      </div>
    </section>

    <ConversationPanel
      :messages="voice.messages.value"
      :partial-transcript="voice.partialTranscript.value"
    />

    <p v-if="voice.error.value" class="error">{{ voice.error.value }}</p>
    <VoiceControls
      :connected="voice.connected.value"
      :state="voice.state.value"
      @start="voice.start"
      @stop="voice.stop"
      @interrupt="voice.interrupt"
      @record-start="voice.beginUtterance"
      @record-commit="voice.commitUtterance"
      @record-cancel="voice.cancelUtterance"
    />
  </main>
</template>
