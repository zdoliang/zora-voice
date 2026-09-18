<p align="center">
  <img src="../ui/public/z-logo.svg" alt="ZoraVoice Logo" width="96">
</p>

# ZoraVoice 智能语音 Agent 技术说明

> 基于 Fun-ASR （**A**utomatic **S**peech **R**ecognition）实时语音识别、DeepSeek 大语言模型、阿里云百炼双向流式 TTS 与 LangChain Agent 构建的浏览器端实时语音助手。

| 文档信息 | 内容 |
|---|---|
| 项目名称 | ZoraVoice |
| 当前架构 | STT → Agent → TTS 三明治架构 |
| 前端技术 | Vue 3、JavaScript、Vite、Web Audio API、WebSocket |
| 后端技术 | Python、FastAPI、LangChain、LangGraph、WebSocket |
| 核心模型 | Fun-ASR 实时、DeepSeek V4 Flash、Qwen3-TTS Flash Realtime |
| 文档版本 | v1.0 |
| 更新日期 | 2026-08-11 |

---

## 1. 项目概述

ZoraVoice 是一个面向实时人机对话场景的语音智能体 Demo。用户在浏览器中说话后，系统持续采集麦克风音频，通过 WebSocket 发送给后端；后端依次完成实时语音识别、Agent 推理和流式语音合成，再把音频连续返回浏览器播放。

它并不是简单的“录音—上传—等待—播放”应用，而是一条双向流式处理流水线：

1. 用户说话时，音频片段持续上传，ASR 同时产生临时识别结果。
2. 一句话确认结束后，LangChain Agent 开始以流式方式生成文本。
3. 文本增量同步送入双向流式 TTS，不必等待完整答案生成完毕。
4. TTS 音频分片生成后立刻推送到浏览器排队播放。
5. 用户可以中断当前回答，清空播放器并取消后续语音生成。

项目的目标不是只做一个能说话的聊天页面，而是建立一套可继续扩展工具调用、企业知识库、客户服务流程和多模型路由的 VoiceAgent 工程骨架。

### 1.1 核心能力

| 能力 | 当前实现 | 说明 |
|---|---:|---|
| 浏览器麦克风采集 | ✅ | 使用 Web Audio API 和 AudioWorklet |
| 音频实时上行 | ✅ | 16 kHz、单声道、PCM16、小端序 |
| 实时语音识别 | ✅ | 阿里云百炼 Fun-ASR Realtime |
| 大模型流式推理 | ✅ | DeepSeek V4 Flash，OpenAI 兼容协议 |
| LangChain Agent | ✅ | 支持消息流、会话状态和工具调用 |
| 网络搜索工具 | ✅ | 智谱 Web Search `search_pro` |
| 双向流式语音合成 | ✅ | Qwen3-TTS Flash Realtime |
| 音频实时下行播放 | ✅ | 24 kHz PCM16 分片调度播放 |
| 手动打断 | ✅ | 取消 Agent/TTS 并清空前端播放队列 |

---

## 2. 从 VoiceAgent 需求到架构选择

### 2.1 VoiceAgent 的本质

一个完整的语音智能体需要同时解决三个问题：

- **听懂**：把连续音频转成稳定、可用的文本，并判断用户何时说完。
- **思考与行动**：理解用户意图、维护上下文、调用工具或业务系统并生成回答。
- **自然表达**：把文本低延迟地转换成自然语音，同时支持暂停、取消和打断。

因此，VoiceAgent 并不是单个模型，而是音频系统、模型系统、Agent 系统和实时通信系统的组合。

```mermaid
flowchart LR
    U["用户说话"] --> MIC["浏览器麦克风"]
    MIC --> STT["听懂：实时 STT"]
    STT --> AGENT["思考：LLM Agent"]
    AGENT --> TOOL["行动：搜索或企业工具"]
    TOOL --> AGENT
    AGENT --> TTS["表达：流式 TTS"]
    TTS --> PLAYER["浏览器音频播放器"]
    PLAYER --> U
```

### 2.2 VoiceAgent 的三种主流架构

从工程实现角度，可以把 VoiceAgent 分成三种：

1. **级联式三明治架构（STT → Agent/LLM → TTS）**。
2. **原生实时 Speech-to-Speech 架构（Audio → Realtime Model → Audio）**。
3. **半级联混合架构（Audio → Realtime Model → Text → TTS）**。

```mermaid
flowchart TB
    INPUT["用户音频"]

    subgraph A["① 三明治 / Cascaded Pipeline"]
        A1["STT"] --> A2["文本 Agent / LLM"] --> A3["独立 TTS"]
    end

    subgraph B["② 原生 Speech-to-Speech"]
        B1["单一 Realtime 多模态模型\n直接理解并生成语音"]
    end

    subgraph C["③ 半级联 / Half-cascade"]
        C1["Realtime 多模态模型\n理解语音并输出文本"] --> C2["独立 TTS"]
    end

    INPUT --> A1
    INPUT --> B1
    INPUT --> C1
    A3 --> OUTPUT["语音回答"]
    B1 --> OUTPUT
    C2 --> OUTPUT
```

### 2.3 架构一：级联式三明治架构

三明治架构也称顺序管线或级联架构，由三个职责清晰的模型组成：

```text
用户音频 → 实时 STT → 用户文本 → Agent/LLM/工具 → 回答文本 → 流式 TTS → 回答音频
```

#### 工作方式

- STT 持续接收音频，输出临时转写和最终转写。
- 文本 Agent 根据转写内容维护上下文、推理和调用工具。
- LLM 一边生成文本，独立 TTS 一边把文本增量转换成声音。
- 系统能够在每个阶段记录输入、输出、耗时和异常。

#### 优势

- **可组合**：ASR、LLM 和 TTS 可以分别选择最适合业务的厂商和模型。
- **Agent 能力成熟**：文本 LLM 容易接入 LangChain、RAG、MCP 和企业业务工具。
- **输出可控制**：进入 TTS 的最终文本可以审核、替换、脱敏或精确播报。
- **容易审计**：用户转写、模型回答和工具调用都有明确文本记录。
- **可独立优化**：可以分别调整识别热词、Agent 提示词、TTS 音色和发音词典。
- **故障可降级**：某一供应商异常时，可以只切换对应阶段。

#### 局限

- 三个模型都会贡献延迟，需要真正的全链路流式处理。
- 文本中间层可能丢失语气、情绪、节奏等声音信息。
- 服务连接、取消、错误恢复和状态同步比单模型方案复杂。
- 用户何时说完、何时允许打断，需要额外的 VAD 和轮次管理。

#### 适合场景

客服、企业知识助手、订单办理、信息咨询、金融和政务辅助等需要工具调用、精确话术、引用、审计与供应商可替换性的业务。

### 2.4 架构二：原生 Speech-to-Speech 架构

原生 S2S 使用一个实时多模态模型直接消费音频并生成音频。实现内部可能仍包含复杂模块，但应用层不再显式编排独立的 STT 和 TTS。

```text
用户音频 → Realtime Speech-to-Speech Model → 回答音频
```

#### 优势

- **链路短、基础延迟低**：减少 STT、LLM、TTS 之间的交接等待。
- **保留副语言信息**：模型能感知语速、重音、停顿、情绪和语调。
- **表达更自然**：适合笑声、犹豫、强调和富有情感的连续对话。
- **应用层组件较少**：连接和模型配置在形式上更简单。

#### 局限

- 中间文本不一定实时、完整或稳定，实时字幕和审计更困难。
- 难以保证逐字播报固定话术，输出可控性取决于模型能力。
- 工具调用、结构化输出和复杂工作流的成熟度因模型而异。
- 整条音频链路通常绑定同一供应商，更换单个能力较困难。
- 模型出了问题时，不容易判断错误来自听懂、推理还是表达阶段。

#### 适合场景

陪伴、开放式闲聊、语言口语对练、游戏角色和强调情绪互动的体验型应用，尤其适合“自然度和极低延迟高于精确审计”的场景。

### 2.5 架构三：半级联混合架构

半级联架构用实时多模态模型理解用户语音并产生文本回答，再使用独立 TTS 精确合成输出。它省去了独立 STT，但保留了对最终播报声音的控制。

```text
用户音频 → Realtime Model（理解语音并输出文本）→ 独立 TTS → 回答音频
```

#### 优势

- 输入侧保留语气、情感、节奏等信息，不完全依赖纯文本转写。
- 输出侧仍能选择企业音色、调整语速，并精确播报合规话术。
- 比纯 S2S 更容易在合成前执行文本脱敏、内容检查和品牌用语替换。
- 独立 TTS 可以跨不同会话或业务保持统一的企业声音形象。

#### 局限

- 并非所有实时模型都支持稳定的纯文本输出模式。
- 缺少独立实时 STT 时，partial 字幕和完整用户转写可能延迟或缺失。
- 工具调用和审计能力仍受实时模型平台约束。
- 需要同时维护实时模型和 TTS，运维复杂度低于三段级联但高于纯 S2S。

#### 适合场景

需要理解用户情绪，同时要求统一品牌音色、固定播报内容或稳定输出质量的语音应用，例如高端客服、角色化助手和情感陪练。

### 2.6 三种架构完整对比

| 比较维度 | **三明治：STT → Agent → TTS** | 原生 Speech-to-Speech | 半级联：Realtime → TTS |
|---|---|---|---|
| 应用层模型数量 | 3 个独立阶段 | 1 个实时模型 | 1 个实时模型 + 1 个 TTS |
| 输入理解 | 主要基于 STT 文本 | 直接理解音频和语气 | 直接理解音频和语气 |
| 输出方式 | 独立 TTS | 模型原生音频 | 独立 TTS |
| 理论最低延迟 | 中等，可通过流式显著优化 | 通常最低 | 较低到中等 |
| 实时转写 | **天然支持 partial/final** | 通常延迟或需另加 STT | 通常延迟或需另加 STT |
| 工具调用成熟度 | **高，文本 Agent 生态成熟** | 依赖实时模型平台 | 依赖实时模型平台 |
| RAG/企业流程 | **容易集成和调试** | 供应商相关 | 供应商相关 |
| 固定话术播报 | **可精确控制** | 难以保证逐字一致 | 可精确控制 |
| 情绪与语气理解 | 经 STT 后有所损失 | **最好** | **较好** |
| 声音表现力 | 取决于所选 TTS | **通常最好** | 取决于所选 TTS |
| 文本留痕 | **输入、输出均完整** | 通常有限 | 主要保留输出文本 |
| 合规与审计 | **最容易实施** | 难度最高 | 中等 |
| 模型独立替换 | **STT/LLM/TTS 均可替换** | 通常整体替换 | TTS 可独立替换 |
| 故障定位 | **阶段边界清晰** | 黑盒程度较高 | 中等 |
| 供应商锁定 | **相对最低** | 最高 | 中等 |
| 工程编排复杂度 | 最高 | 最低 | 中等 |
| 典型取舍 | 控制、能力与审计优先 | 延迟、自然度优先 | 输入感知与输出控制折中 |

### 2.7 为什么本项目重点选择三明治架构

本项目不是只追求“能尽快发出声音”，而是要形成一套可以接入企业知识、搜索和业务系统的 Agent 骨架。综合需求后，三明治架构最匹配项目目标：

| 项目需求 | 三明治架构如何满足 |
|---|---|
| 使用国产模型组合 | Fun-ASR、DeepSeek、Qwen TTS 可以独立选型 |
| 使用 LangChain 官方 Agent 方式 | DeepSeek 作为标准 ChatModel 接入 `create_agent` |
| 支持网络搜索和更多工具 | 文本 Agent 的 Tool Calling 链路成熟、可观测 |
| 显示实时字幕 | Fun-ASR 可以产生 partial 和 final 文本 |
| 企业审计 | 用户文本、Agent 文本、工具参数和来源都可以记录 |
| 精确控制回答 | 文本进入 TTS 前可做审核、脱敏、截断和格式处理 |
| 后续更换模型 | 各阶段适配器独立，前端协议和会话层可以保持稳定 |

当前项目的实际“国产模型三明治”为：

```mermaid
flowchart LR
    USER["用户 16 kHz PCM 音频"] --> ASR["Fun-ASR Realtime\n听懂"]
    ASR -->|"partial / final 文本"| AGENT["LangChain + DeepSeek V4 Flash\n推理与行动"]
    AGENT <-->|"需要时调用"| SEARCH["智谱 Web Search\n实时信息"]
    AGENT -->|"流式文本增量"| TTS["Qwen3-TTS Flash Realtime\n表达"]
    TTS -->|"24 kHz PCM 音频"| USER

    classDef current fill:#fff1f2,stroke:#fb3a4e,stroke-width:2px,color:#222;
    class ASR,AGENT,SEARCH,TTS current;
```

为弥补三明治架构的延迟劣势，当前代码不是“串行等待三次”，而是实现了重叠执行的流式管线：

- **输入流式化**：浏览器约每 100 ms 上送一个 PCM 分片，Fun-ASR 同步识别。
- **识别增量化**：partial 立即显示，final 到达后马上触发 Agent。
- **推理流式化**：LangChain 使用消息流，不等待完整回答。
- **合成双向化**：LLM 文本增量持续写入 Qwen TTS，音频增量持续返回。
- **播放分片化**：浏览器拿到首个 PCM 包便加入播放调度。
- **任务可取消**：中断会同时作用于 Agent、TTS 和前端播放队列。

因此，本项目的重点不是简单拼接三个 API，而是把三个独立模型编排成一条可取消、可观测、可替换的实时流水线。

---

## 3. 当前项目总体架构

### 3.1 逻辑架构

```mermaid
flowchart LR
    subgraph Browser["浏览器 / Vue 前端"]
        UI["交互界面"]
        CAP["麦克风采集"]
        WORKLET["AudioWorklet\n重采样与 PCM16 编码"]
        WSCLIENT["WebSocket 客户端"]
        PCMPLAYER["PCM 流式播放器"]
        UI --> CAP --> WORKLET --> WSCLIENT
        WSCLIENT --> PCMPLAYER --> UI
    end

    subgraph Backend["FastAPI Agent 后端"]
        WSSERVER["/ws/voice"]
        SESSION["VoiceSession\n会话编排器"]
        ASR["Fun-ASR 适配器"]
        LC["LangChain Agent"]
        SEARCH["智谱网络搜索工具"]
        TTS["Qwen 双向 TTS 适配器"]
        WSSERVER --> SESSION
        SESSION --> ASR
        ASR --> SESSION
        SESSION --> LC
        LC <--> SEARCH
        LC --> SESSION
        SESSION --> TTS
        TTS --> SESSION
    end

    WSCLIENT <-->|"JSON 事件 + 二进制 PCM"| WSSERVER
    ASR <-->|"DashScope 实时连接"| ALIASR["阿里云 Fun-ASR"]
    LC <-->|"OpenAI 兼容流式 API"| DS["DeepSeek V4 Flash"]
    SEARCH <-->|"Web Search API"| ZS["智谱搜索"]
    TTS <-->|"双向 WebSocket"| ALITTS["阿里云 Qwen TTS"]
```

### 3.2 技术选型

| 层次 | 技术/模型 | 选型原因 |
|---|---|---|
| UI 框架 | Vue 3 + JavaScript | 组件化、结构清晰，适合快速构建交互界面 |
| 构建工具 | Vite | 启动快，开发体验轻量 |
| 音频采集 | Web Audio API + AudioWorklet | 可在独立音频线程中稳定处理实时 PCM |
| 实时通信 | WebSocket | 同一连接可承载双向事件和二进制音频 |
| Web 服务 | FastAPI | 原生异步能力较好，WebSocket 支持直接 |
| Agent 框架 | LangChain + LangGraph | 提供模型抽象、工具调用、流式事件和会话检查点 |
| STT | Fun-ASR Realtime | 支持实时流式中文识别，并提供 Python SDK |
| LLM | DeepSeek V4 Flash | 通过 OpenAI 兼容接口接入 LangChain，支持流式生成和工具调用 |
| TTS | Qwen3-TTS Flash Realtime | 支持文本增量输入和音频增量输出 |
| 搜索 | 智谱 Web Search | 可作为 LangChain Tool 扩展实时信息获取能力 |

### 3.3 模型“可插拔”边界

项目没有让业务会话直接依赖供应商 SDK，而是通过适配器隔离差异：

```mermaid
flowchart TB
    SESSION["VoiceSession"] --> ASRPORT["ASR 适配边界"]
    SESSION --> LLMPORT["ChatModel / Agent 边界"]
    SESSION --> TTSPORT["TTS 适配边界"]
    ASRPORT --> FUNASR["当前：Fun-ASR Realtime"]
    ASRPORT -.-> OTHERASR["未来：其他实时 ASR"]
    LLMPORT --> DEEPSEEK["当前：DeepSeek"]
    LLMPORT -.-> OTHERLLM["未来：Qwen / GLM / 私有模型"]
    TTSPORT --> QWENTTS["当前：Qwen Realtime TTS"]
    TTSPORT -.-> OTHERTTS["未来：其他双向 TTS"]
```

更换模型时，主要修改 `agent/providers` 下的适配器或模型初始化配置，而不是重写前端和整个会话流程。

---

## 4. 一次语音对话是怎样完成的

### 4.1 端到端时序

```mermaid
flowchart LR
    USER[用户] --> UI[ZoraVoice 前端]
    UI <--> WS[WebSocket]
    WS <--> API[ZoraVoice 后端]
    API --> ASR[语音识别]
    API --> LLM[智能编排]
    API --> TTS[语音合成]
```

### 4.2 会话状态机

```mermaid
stateDiagram-v2
    [*] --> disconnected
    disconnected --> connecting: 用户启动会话
    connecting --> ready: WebSocket 和模型服务就绪
    ready --> recording: 用户按住说话
    thinking --> recording: 按住并打断思考
    speaking --> recording: 按住并打断回答
    recording --> finalizing: 用户松手提交
    recording --> ready: 用户取消录音
    finalizing --> thinking: 合并最终识别文本
    finalizing --> ready: 没有识别到有效文本
    thinking --> speaking: 收到首批 TTS 音频
    speaking --> ready: 回答播放结束
    thinking --> ready: 用户中断
    speaking --> ready: 用户中断
    connecting --> error: 建连失败
    ready --> error: 服务异常
    recording --> error: ASR 异常
    finalizing --> error: ASR 异常
    thinking --> error: 模型或工具异常
    speaking --> error: TTS 或播放异常
    error --> connecting: 用户重试
    ready --> disconnected: 用户停止
    recording --> disconnected: 用户停止
    speaking --> disconnected: 用户停止
```

这里的状态不仅用于界面展示，也用于协调麦克风、模型任务、TTS 和播放器，防止多个回答互相覆盖。

---

## 5. 前后端通信协议

同一个 WebSocket 连接同时传输 JSON 控制事件和二进制音频。这样可以保持事件顺序，减少维护多条连接的复杂度。

### 5.1 浏览器发送给后端

| 数据类型 | 内容 | 用途 |
|---|---|---|
| JSON `utterance.start` | `{"type":"utterance.start"}` | 按下按钮，建立一轮录音并打断旧回答 |
| Binary | 16 kHz、单声道、PCM16 LE | 仅在按住期间发送的麦克风音频 |
| JSON `utterance.commit` | `{"type":"utterance.commit"}` | 松手并提交当前录音 |
| JSON `utterance.cancel` | `{"type":"utterance.cancel"}` | 取消当前录音，不调用 Agent |
| JSON `interrupt` | `{"type":"interrupt"}` | 取消当前 Agent/TTS 回答 |
| JSON `session.stop` | `{"type":"session.stop"}` | 主动结束当前语音会话 |

### 5.2 后端发送给浏览器

| 事件 | 典型数据 | 含义 |
|---|---|---|
| `session.ready` | 会话已初始化 | 前端可以开始发送音频 |
| `state.changed` | `ready/recording/finalizing/thinking/speaking` | 更新 UI 状态 |
| `utterance.started` | 无需额外字段 | 后端已经建立录音轮次 |
| `utterance.committing` | 无需额外字段 | 正在等待 ASR 确认末尾文本 |
| `utterance.cancelled` / `utterance.empty` | 无需额外字段 | 录音已取消或未识别到内容 |
| `stt.partial` | 临时识别文本 | 展示用户正在说的内容 |
| `stt.final` | 最终识别文本 | 固化本轮用户消息 |
| `agent.started` | 本轮推理开始 | 标识 Agent 进入工作状态 |
| `agent.delta` | 回答文本增量 | 流式显示助手回答 |
| `agent.finished` | 完整回答结束 | 结束本轮文本生成 |
| `tts.started` | TTS 已开始 | 标识进入语音输出阶段 |
| `tts.finished` | TTS 已完成 | 当前回答的音频生成结束 |
| `playback.clear` | 无需附带音频 | 前端立即清空待播放音频 |
| `error` | 错误来源和信息 | 统一显示服务异常 |
| Binary | 24 kHz、单声道、PCM16 LE | TTS 实时音频数据 |

Fun-ASR Python SDK 在连续约 23 秒没有收到音频帧时会结束 Recognition。项目因此
不会在页面待机阶段维持 ASR 请求，而是在每次按住按钮时创建、松手或取消后关闭；
下一次按住再创建新任务。ASR 单轮错误会恢复为 `ready`，允许用户直接重试。

事件格式：

```json
{
  "type": "stt.final",
  "text": "请帮我查询今天北京的天气。"
}
```

生产环境中建议给每条事件补充 `session_id`、`turn_id`、`sequence`、`timestamp` 和 `trace_id`，用于乱序保护、链路追踪和问题审计。

---

## 6. 项目代码结构

```text
ZoraVoice/
├─ agent/                         # Python Agent 后端
│  ├─ main.py                     # FastAPI 入口、健康检查、WebSocket 路由
│  ├─ config.py                   # 非敏感模型与音频配置
│  ├─ events.py                   # 内部事件和前端线协议定义
│  ├─ session.py                  # STT、Agent、TTS 会话编排核心
│  ├─ llm_agent.py                # DeepSeek ChatModel 与 LangChain Agent
│  ├─ providers/
│  │  ├─ fun_asr.py               # Fun-ASR 实时适配器
│  │  └─ aliyun_tts.py            # Qwen 双向流式 TTS 适配器
│  └─ tools/
│     └─ web_search.py            # 智谱网络搜索工具
├─ ui/                            # Vue 前端，和后端代码完全分离
│  ├─ public/
│  │  ├─ z-logo.svg               # ZoraVoice 项目 Logo
│  │  └─ audio-worklet.js         # 音频采集、重采样与 PCM16 转换
│  ├─ src/
│  │  ├─ composables/
│  │  │  └─ useVoiceAgent.js      # 前端语音会话状态管理
│  │  └─ services/
│  │     ├─ microphone.js         # 麦克风权限和 AudioContext
│  │     ├─ pcmPlayer.js           # 流式 PCM 播放调度
│  │     └─ voiceSocket.js         # WebSocket 客户端封装
│  └─ package.json
├─ docs/
│  
├─ .env                           # 本地密钥，不应提交版本库
├─ .env.example                   # 环境变量模板
├─ requirements.txt               # Python 依赖
└─ start-all.py                   # 同时启动前端和后端
```

---

## 7. 企业级 VoiceAgent 架构

当项目从单机 Demo 进入试点和生产环境后，建议把“实时媒体链路”和“Agent 业务链路”分别治理。

```mermaid
flowchart TB
    USER["Web / App / 电话用户"] --> EDGE["API Gateway / WAF / 身份认证"]
    EDGE --> MEDIA["实时媒体网关\nWebSocket 或 WebRTC"]
    MEDIA --> ORCH["Voice Session Orchestrator"]

    ORCH --> ROUTER["模型路由与降级"]
    ROUTER --> ASR1["主 ASR"]
    ROUTER -.-> ASR2["备用 ASR"]
    ROUTER --> LLM1["主 LLM"]
    ROUTER -.-> LLM2["备用 LLM"]
    ROUTER --> TTS1["主 TTS"]
    ROUTER -.-> TTS2["备用 TTS"]

    ORCH --> AGENT["Agent Runtime"]
    AGENT --> RAG["企业知识库 / RAG"]
    AGENT --> TOOLGW["工具网关"]
    TOOLGW --> CRM["CRM / 工单 / 订单"]
    TOOLGW --> SEARCH["受控网络搜索"]
    TOOLGW --> APPROVAL["高风险操作审批"]

    ORCH --> REDIS["Redis\n会话和分布式协调"]
    AGENT --> DB["PostgreSQL\n配置、审计和业务数据"]
    ORCH --> EVENT["事件总线"]

    EDGE --> OBS["日志 / 指标 / Trace / 告警"]
    MEDIA --> OBS
    ORCH --> OBS
    AGENT --> OBS
    TOOLGW --> OBS

    POLICY["安全、隐私、内容策略"] --> EDGE
    POLICY --> ORCH
    POLICY --> AGENT
    POLICY --> TOOLGW
```



---

## 8. 典型企业应用场景

| 场景 | VoiceAgent 能力 | 关键集成 | 重点指标 |
|---|---|---|---|
| 智能客服 | 问题解答、订单查询、工单创建、人工转接 | CRM、工单、订单系统 | 一次解决率、转人工率、满意度 |
| 企业知识助手 | 语音提问、制度查询、会议辅助 | 企业知识库、权限目录 | 引用准确率、知识命中率 |
| 销售助手 | 产品讲解、线索收集、会后摘要 | CRM、产品库、日历 | 有效线索率、预约转化率 |
| 内容陪练 | 口语练习、追问、反馈和个性化指导 | 内容库、用户档案 | 任务完成率、有效互动时长 |
| 坐席辅助 | 实时转写、知识推荐、合规提醒 | 呼叫中心、质检平台 | 平均处理时长、坐席采纳率 |
| 智能硬件 | 家庭或设备语音控制 | IoT 平台、设备权限 | 指令成功率、离线降级能力 |

在医疗、金融、政务等高风险行业，VoiceAgent 应定位为辅助系统。关键结论和高风险操作需要专业人员复核，并保留完整审计证据。

---



40%，Harness架构的Agent

60%，30%Harness架构是什么，怎么做？
