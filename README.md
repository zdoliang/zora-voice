# ZoraVoice

> 基于 WebSocket 的实时语音 Agent —— 语音输入、流式推理、语音输出，全程低延迟

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Node](https://img.shields.io/badge/node-18%2B-green.svg)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Frontend](https://img.shields.io/badge/frontend-Vue_3-42b883.svg)](https://vuejs.org/)
[![Backend](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)

ZoraVoice 是一个端到端的实时语音交互系统。用户在浏览器按下说话，后端同步完成 **语音识别 → Agent 推理 → 语音合成** 三段式流式处理，文本增量与 PCM 音频并行返回前端，支持随时打断。

<p align="center">
  <img src="ui/dist/z-logo.svg" alt="ZoraVoice Logo" width="120" />
</p>

---

## 核心特性

- 🎤 **Push-to-Talk 语音输入** —— 浏览器端 Web Audio API 采集 16 kHz PCM16 音频
- ⚡ **三段式流式处理** —— STT → Agent → TTS，全链路异步流式输出
- 🔊 **PCM 音频增量播放** —— 24 kHz 实时 TTS 合成，边生成边播放
- 🎯 **语音打断** —— Agent 回复过程中可随时打断，会话自动重建
- 🌐 **Web Search 工具** —— Agent 可调用联网搜索增强实时问答
- 🧹 **异步资源清理** —— ASR / Agent / TTS / WebSocket 会话统一回收

## 系统架构

```
Browser
  ├─ Web Audio API / AudioWorklet：采集 16 kHz PCM16 音频
  ├─ WebSocket JSON：状态、转写、文本和控制事件
  └─ WebSocket Binary：24 kHz PCM16 TTS 音频
          │
          ▼
FastAPI WebSocket
  └─ VoiceSession：会话状态机、任务取消和统一发送队列
       ├─ Fun-ASR：实时语音识别
       ├─ DeepSeek + LangChain：流式 Agent 推理
       └─ Qwen TTS：实时语音合成
```

后端使用单一发送协程串行写入 WebSocket，避免 ASR、Agent、TTS 多个异步任务并发写连接导致事件或音频顺序错乱。

## 技术栈

| 层级 | 技术 |
|------|------|
| 前端 | Vue 3、Vite、JavaScript、Web Audio API、WebSocket |
| 后端 | Python 3.11+、FastAPI、asyncio、WebSocket |
| Agent | LangChain、LangGraph、DeepSeek |
| 语音服务 | 阿里云百炼 Fun-ASR、Qwen TTS |
| 工具 | 智谱 Web Search（可选） |

## 环境要求

- Python 3.11+
- Node.js 18+
- Yarn（或启用 Corepack）
- 阿里云百炼 API Key（Fun-ASR + Qwen TTS）
- DeepSeek API Key（Agent 推理）

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/Zdoliang/zora-voice.git
cd zora-voice
```

### 2. 配置环境变量

复制模板并填写真实密钥：

```bash
cp .env.example .env
```

编辑 `.env`：

```env
# 阿里云百炼 API Key（Fun-ASR + Qwen TTS 共用）
DASHSCOPE_API_KEY=your_dashscope_key_here
DASHSCOPE_WORKSPACE_ID=        # 可选

# DeepSeek API Key（Agent 推理必填）
DEEPSEEK_API_KEY=your_deepseek_key_here

# 智谱 Web Search（可选，留空则联网搜索不可用）
ZHIPU_API_KEY=
```

> ⚠️ 不要将 `.env` 提交到 Git。`.env` 已在 `.gitignore` 中。

### 3. 安装依赖

```bash
# 后端
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 前端
cd ui && corepack yarn install && cd ..
```

### 4. 启动

**一键启动**（推荐开发使用）：

```bash
python3 start-all.py
```

**分别启动**：

```bash
# 后端
python3 -m uvicorn agent.main:app --reload --host 127.0.0.1 --port 8000

# 前端（另一个终端）
cd ui && corepack yarn dev
```

浏览器访问 http://127.0.0.1:5173 ，首次使用请允许麦克风权限。

## 项目结构

```
zora-voice/
├── agent/                     # 后端核心
│   ├── main.py                # FastAPI 应用入口
│   ├── config.py              # 配置集中管理（密钥从 .env 读取）
│   ├── session.py             # WebSocket 会话状态机
│   ├── events.py              # 事件定义
│   ├── llm_agent.py           # LangChain Agent 封装
│   ├── providers/             # 语音服务 Provider
│   │   ├── fun_asr.py         # Fun-ASR 实时识别
│   │   └── aliyun_tts.py      # Qwen TTS 实时合成
│   ├── middleware/            # 消息中间件
│   │   └── message_sanitize.py
│   └── tools/                 # Agent 工具
│       └── web_search.py
├── ui/                        # Vue 3 前端
│   ├── src/
│   │   ├── components/        # VoiceControls / ConversationPanel / StatusIndicator
│   │   ├── services/          # voiceSocket / microphone / pcmPlayer
│   │   └── composables/
│   └── dist/                  # 构建产物
├── tests/                     # 单元测试
├── docs/                      # 架构设计文档
├── .env.example               # 环境变量模板
├── requirements.txt           # Python 依赖
├── start-all.py               # 前后端一键启动
└── README.md
```

## 协议说明

### 客户端 → 服务端

| 类型 | 内容 |
|------|------|
| Binary | 16 kHz、单声道、PCM16 little-endian 麦克风音频 |
| JSON | `{"type": "utterance.start"}` —— 开始录音 |
| JSON | `{"type": "utterance.commit"}` —— 提交录音 |
| JSON | `{"type": "utterance.cancel"}` —— 取消录音 |
| JSON | `{"type": "interrupt"}` —— 中断当前回复 |
| JSON | `{"type": "session.stop"}` —— 结束会话 |

### 服务端 → 客户端

| 类型 | 内容 |
|------|------|
| JSON | 状态 / 转写 / Agent 文本 / 错误事件 |
| Binary | 24 kHz、单声道、PCM16 little-endian TTS 音频 |

## 测试

```bash
# 运行单元测试
python3 -m unittest discover -s tests -v

# 语法检查
python3 -m compileall -q agent start-all.py tests
```

## 关键工程难点

### 1. 实时链路的并发顺序
ASR、Agent、TTS 都是异步流式任务。项目使用 `asyncio.Queue` 和单一发送协程，将 JSON 事件和 PCM 音频按顺序写入 WebSocket，彻底避免多路并发写导致的消息穿插。

### 2. 语音打断与会话重建
打断时需同时取消 Agent 任务、终止当前 TTS 响应、清空前端播放队列。由于 TTS Provider 在取消后底层会话会终止，项目会自动重建 TTS 连接和事件消费任务，保证后续轮次仍有语音。

### 3. 前端播放竞态
PCM 播放器使用代次标记（generation counter）。清空队列后，旧轮次尚未完成的异步音频不会继续调度，避免旧回答污染新回答。

## 开发分支策略

| 分支 | 用途 | 说明 |
|------|------|------|
| `main` | 发布分支 | 稳定、可运行的版本，Tag 从此产生 |
| `dev` | 开发分支 | 日常开发的集成分支，功能合并到此验证后再合入 `main` |

### 推荐工作流

```bash
# 功能开发
git checkout dev
git pull origin dev
git checkout -b feature/xxx
# ... 开发 ...
git commit -m "feat: xxx"
git push origin feature/xxx
# PR 合入 dev → 验证通过 → 合入 main → 打 Tag 发布
```

## 贡献

欢迎 Issue 和 Pull Request！提交前请：

1. Fork 本仓库
2. 创建功能分支（`git checkout -b feature/amazing-feature`）
3. 提交更改（`git commit -m 'feat: add amazing feature'`）
4. 推送分支（`git push origin feature/amazing-feature`）
5. 提交 Pull Request

## License

[MIT License](./LICENSE) —— 自由使用、修改、分发，保留版权声明即可。

---

<p align="center">
  <sub>Built with ❤️ — ZoraVoice</sub>
</p>
