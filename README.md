# ZoraVoice

基于 LangChain Sandwich 架构的实时语音助手：

- STT：阿里云百炼 `qwen-audio-3.0-asr-flash-streaming`
- Agent：DeepSeek `deepseek-v4-flash`（通过 `langchain-openai`）
- TTS：阿里云百炼 `qwen3-tts-flash-realtime`
- 后端：FastAPI + WebSocket
- 前端：Vue 3 + Vite + JavaScript

联网搜索使用智谱 Web Search。在 `.env` 中增加以下私密配置即可启用：

```env
ZHIPU_API_KEY=
```

## 一键启动

在项目根目录激活 Python 环境后执行。项目支持 Conda、macOS 和 Linux：

```bash
conda activate langchain_v1.2
python start-all.py
```

如果不想激活环境，也可以直接使用当前环境的 Python 解释器：

```bash
python3 start-all.py
```

脚本会同时启动前端和后端。按 `Ctrl+C` 可以同时停止两个服务。

## 启动后端

在项目根目录填写 `.env` 后执行：

```bash
python -m uvicorn agent.main:app --reload --host 127.0.0.1 --port 8000
```

## 启动前端

```bash
cd ui
corepack yarn install
corepack yarn dev
```

浏览器打开 `http://127.0.0.1:5173`，允许麦克风权限后即可开始对话。

浏览器向后端发送 16 kHz、单声道、PCM16 小端序音频；后端以二进制 WebSocket 帧返回 24 kHz PCM16 音频。
