<script setup>
import { computed, ref, watch } from 'vue'

const props = defineProps({
  connected: Boolean,
  state: { type: String, required: true },
})
const emit = defineEmits([
  'start',
  'stop',
  'interrupt',
  'record-start',
  'record-commit',
  'record-cancel',
])

const pressing = ref(false)
// 后端就绪以及 Agent 正在思考/播报时都可以开始新一轮录音；后两种情况会先打断旧回答。
const canRecord = computed(() =>
  props.connected && ['ready', 'thinking', 'speaking'].includes(props.state),
)
// 按下后页面状态会切换成 recording。如果此时把按钮设为 disabled，部分浏览器会直接
// 中断 Pointer 事件序列，导致松手时收不到 pointerup，最终无法提交这一轮语音。
const recordDisabled = computed(() => !pressing.value && !canRecord.value)
const recordLabel = computed(() => {
  if (pressing.value || props.state === 'recording') return '正在聆听，松开发送'
  if (props.state === 'finalizing') return '正在确认语音…'
  if (props.state === 'thinking') return '按住说话可打断思考'
  if (props.state === 'speaking') return '按住说话可打断回答'
  return '按住说话'
})

function beginPress(event) {
  if (!canRecord.value || pressing.value) return
  event.preventDefault()
  pressing.value = true
  if (Number.isInteger(event.pointerId)) {
    try {
      event.currentTarget.setPointerCapture(event.pointerId)
    } catch {
      // 键盘事件或已经失去指针时无需捕获。
    }
  }
  emit('record-start')
}

function commitPress(event) {
  if (!pressing.value) return
  event.preventDefault()
  pressing.value = false
  emit('record-commit')
}

function cancelPress(event) {
  if (!pressing.value) return
  event?.preventDefault()
  pressing.value = false
  emit('record-cancel')
}

function handleKeyDown(event) {
  if (!['Enter', ' '].includes(event.key) || event.repeat) return
  beginPress(event)
}

function handleKeyUp(event) {
  if (!['Enter', ' '].includes(event.key)) return
  commitPress(event)
}

// 连接异常时，录音控制层会关闭麦克风；这里同步复位按钮，避免仍显示“松开发送”。
watch(
  () => props.state,
  (state) => {
    if (['error', 'disconnected'].includes(state)) pressing.value = false
  },
)
</script>

<template>
  <div class="controls">
    <button v-if="!connected" class="button button--primary" :disabled="state === 'connecting'" @click="$emit('start')">
      {{ state === 'connecting' ? '正在连接…' : '开始对话' }}
    </button>
    <template v-else>
      <button
        class="button button--talk"
        :class="{ 'button--talking': pressing || state === 'recording' }"
        :disabled="recordDisabled"
        type="button"
        @pointerdown="beginPress"
        @pointerup="commitPress"
        @pointercancel="cancelPress"
        @lostpointercapture="cancelPress"
        @keydown="handleKeyDown"
        @keyup="handleKeyUp"
        @contextmenu.prevent
      >
        <span class="button__mic" aria-hidden="true"></span>
        {{ recordLabel }}
      </button>
      <button class="button button--quiet" type="button" @click="emit('stop')">结束会话</button>
    </template>
  </div>
</template>
