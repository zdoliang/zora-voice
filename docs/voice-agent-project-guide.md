<p align="center">
  <img src="../ui/public/z-logo.svg" alt="ZoraVoice Logo" width="96">
</p>

# ZoraVoice 智能语音代理项目详细介绍

> 基于 Fun-ASR 实时语音识别、DeepSeek 大语言模型、阿里云百炼双向流式 TTS 与 LangChain Agent 构建的浏览器端实时语音助手。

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
| 多租户、鉴权、审计 | ⏳ | 属于企业化演进范围 |
| 持久化会话与分布式部署 | ⏳ | 当前使用进程内会话状态 |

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

这里需要说明不同资料的分类口径：项目参考的 LangChain 文档将生产 VoiceAgent 概括为两大主架构，即三明治和原生 Speech-to-Speech；工程框架通常还会把两者之间的 Half-cascade 单独列为第三种方案。因此，“三种架构”不是互相矛盾的三个标准，而是两条主路线加一种混合路线。可对照 [LangChain Voice agents](https://docs.langchain.com/oss/python/langchain/voice-agent) 与 [LiveKit Pipeline types](https://docs.livekit.io/agents/models/pipelines/)。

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
- 工具调用、结构化输出和复杂工作流的成熟度因平台而异。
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

因此，本项目的重点不是简单拼接三个 API，而是把三个独立模型编排成一条可取消、可观测、可替换的实时流水线。这与 LangChain 官方 Voice Agent 资料中采用三明治架构的核心理由一致。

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
sequenceDiagram
    autonumber
    actor User as 用户
    participant UI as Vue 前端
    participant WS as FastAPI WebSocket
    participant Session as VoiceSession
    participant ASR as Fun-ASR
    participant Agent as LangChain Agent
    participant Tool as 网络搜索/业务工具
    participant TTS as Qwen 双向 TTS

    User->>UI: 点击开始并授权麦克风
    UI->>WS: 建立 /ws/voice
    WS->>Session: 创建会话并连接 TTS
    Session-->>UI: session.ready / ready
    User->>UI: 按住说话按钮
    UI->>Session: utterance.start
    Session->>ASR: 新建并启动本轮 Recognition
    Session-->>UI: recording

    loop 按住期间，每约 100 ms 一个音频分片
        UI->>Session: 16 kHz PCM16 二进制数据
        Session->>ASR: send_audio_frame
        ASR-->>Session: partial transcript
        Session-->>UI: stt.partial
    end

    User->>UI: 松开说话按钮
    UI->>Session: utterance.commit
    Session->>ASR: 补充短静音，等待最后 final
    ASR-->>Session: 一个或多个 final transcript
    Session->>Session: 合并为一条用户消息
    Session->>ASR: 关闭本轮 Recognition
    Session-->>UI: stt.final / thinking
    Session->>Agent: 合并后的用户文本 + thread_id

    opt Agent 判断需要实时信息
        Agent->>Tool: 调用 web_search
        Tool-->>Agent: 搜索摘要和来源链接
    end

    loop LLM 文本流
        Agent-->>Session: agent.delta
        Session-->>UI: 展示回答增量
        Session->>TTS: append_text
    end

    TTS-->>Session: 24 kHz PCM16 音频分片
    Session-->>UI: 二进制音频
    UI-->>User: 边接收边播放
    Session-->>UI: agent.finished / tts.finished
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
│  ├─ voice-agent.md              # LangChain 官方 Demo 参考资料
│  └─ voice-agent-project-guide.md# 本项目详细介绍文档
├─ .env                           # 本地密钥，不应提交版本库
├─ .env.example                   # 环境变量模板
├─ requirements.txt               # Python 依赖
└─ start-all.py                   # 同时启动前端和后端
```

---

## 7. 核心代码设计

### 7.1 FastAPI 服务入口

[`agent/main.py`](../agent/main.py) 提供两个核心入口：

- `/api/health`：供启动脚本、容器探针和负载均衡器检查服务状态。
- `/ws/voice`：建立语音会话，每个 WebSocket 对应一个 `VoiceSession`。

FastAPI 主要承担协议入口职责，复杂的语音编排没有堆积在路由函数里，而是下沉到会话对象中。

### 7.2 会话编排器

[`agent/session.py`](../agent/session.py) 是当前后端的核心。它负责：

1. 会话启动时建立 TTS 长连接，但不提前启动 ASR。
2. 用户按住时创建单轮 ASR，松手、取消或错误时立即关闭。
3. 接收按住期间的浏览器二进制音频并转发给 ASR。
4. 消费 ASR 的 partial/final，并在松手后合并为一条用户消息。
5. 使用合并后的最终文本创建 Agent 流式任务。
6. 把每个 LLM 文本增量同时发给前端和 TTS。
7. 把 TTS 音频增量通过 WebSocket 发送给浏览器。
8. 在中断、断线和异常时统一取消任务并释放资源。

它相当于整条链路的“交通指挥中心”。供应商 SDK 只负责能力连接，业务时序由 `VoiceSession` 控制。

### 7.3 实时 ASR 适配

[`agent/providers/fun_asr.py`](../agent/providers/fun_asr.py) 将 DashScope SDK 的回调式接口桥接为 `asyncio.Queue`，从而让 FastAPI 异步代码可以用一致的方式消费识别事件。

关键参数包括：

| 参数 | 当前值 | 含义 |
|---|---:|---|
| 模型 | `fun-asr-realtime` | 实时语音识别模型 |
| 输入格式 | PCM16 LE | 原始无头音频流 |
| 采样率 | 16,000 Hz | 适合语音识别的常见采样率 |
| 声道 | 单声道 | 减少带宽和处理成本 |
| 断句静音 | 约 800 ms | 用于判断一句话是否结束 |

供应商 SDK 回调通常运行在自己的线程中，不能直接操作 FastAPI 的事件循环。当前适配器保存主事件循环，并以线程安全方式把事件投递到异步队列，这是供应商 SDK 与 Python 异步系统之间的重要边界。

DashScope 当前 Python SDK 会在连续约 23 秒没有收到音频帧时停止 Recognition。
因此本项目不在页面待机阶段保留 ASR 请求，而是采用“按住时启动、松手时关闭”
的单轮生命周期。这样既与 Push-to-Talk 交互一致，也避免待机超时和无效资源占用。

### 7.4 DeepSeek 与 LangChain Agent

[`agent/llm_agent.py`](../agent/llm_agent.py) 使用 LangChain 官方统一入口 `init_chat_model`，并通过 OpenAI 兼容协议连接 DeepSeek：

```python
return init_chat_model(
    model=DEEPSEEK_MODEL,
    model_provider="openai",
    temperature=1.1,
    api_key=require_env("DEEPSEEK_API_KEY"),
    base_url=DEEPSEEK_BASE_URL,
    max_tokens=DEEPSEEK_V4_MAX_TOKENS,
    streaming=True,
    extra_body={"thinking": {"type": "disabled"}},
)
```

这一方式保留了 LangChain 的模型抽象和 Agent 能力，同时不需要额外引入 `langchain-deepseek`。业务层通过 ChatModel 接口使用模型，供应商地址和模型名集中放在 [`agent/config.py`](../agent/config.py) 中。

Agent 使用 `create_agent` 组织消息、检查点和工具调用，并通过 `astream(..., stream_mode="messages")` 获取文本增量。流式模式可参考 [LangChain Streaming](https://docs.langchain.com/oss/python/langchain/streaming)。

### 7.5 网络搜索工具

[`agent/tools/web_search.py`](../agent/tools/web_search.py) 把智谱 Web Search 包装成 LangChain Tool。当问题涉及天气、新闻或其他时效性信息时，Agent 可以自行决定是否调用搜索工具。

当前实现包含：

- 延迟创建 `ZhipuAiClient`，避免无关请求提前建立客户端。
- 对查询文本做规范化。
- 使用 `search_pro` 搜索引擎。
- 统一整理标题、链接和摘要。
- 捕获服务异常，将可理解的错误返回给 Agent。

企业环境还应加入域名白名单、内容安全检查、结果可信度排序、引用展示和提示词注入防御。接口参数可参考 [智谱 Web Search 官方文档](https://docs.bigmodel.cn/cn/guide/tools/web-search)。

### 7.6 双向流式 TTS

[`agent/providers/aliyun_tts.py`](../agent/providers/aliyun_tts.py) 使用 Qwen Realtime TTS 的双向通信能力：同一连接上一边追加 LLM 文本，一边接收已合成的音频。

| 参数 | 当前值 | 说明 |
|---|---:|---|
| 模型 | `qwen3-tts-flash-realtime` | 实时语音合成 |
| 音色 | `Cherry` | 可在配置中更换 |
| 输出格式 | PCM16 LE | 便于浏览器低成本播放 |
| 采样率 | 24,000 Hz | 兼顾语音效果和带宽 |
| 提交方式 | `server_commit` | 由服务端结合输入判断提交 |

相比“等待完整回答后调用一次 TTS”，双向 TTS 可以让前面已经生成的文本先转为语音，从而压缩用户听到首个声音的等待时间。官方交互说明见 [Qwen 实时语音合成交互流程](https://help.aliyun.com/zh/model-studio/interactive-process-of-qwen-tts-realtime-synthesis)。

### 7.7 浏览器音频处理

前端把实时音频职责拆成三个部分：

| 文件 | 职责 |
|---|---|
| [`microphone.js`](../ui/src/services/microphone.js) | 请求麦克风权限，创建音频上下文和采集节点 |
| [`audio-worklet.js`](../ui/public/audio-worklet.js) | 在音频线程中分片、重采样并转换为 PCM16 |
| [`pcmPlayer.js`](../ui/src/services/pcmPlayer.js) | 将返回的 PCM 分片按时间线连续调度播放 |

AudioWorklet 适合低延迟音频处理，不会把高频音频计算全部压在 UI 主线程。可参考 [MDN AudioWorklet 指南](https://developer.mozilla.org/en-US/docs/Web/API/Web_Audio_API/Using_AudioWorklet)。

### 7.8 打断机制

当用户在回答期间再次按住说话按钮时，前端发送 `utterance.start`。后端随后：

1. 取消当前 Agent 流式任务。
2. 调用 TTS cancel，停止继续合成。
3. 向浏览器发送 `playback.clear`。
4. 前端清空尚未播放的 PCM 队列。
5. 立即进入 recording 状态，采集新问题；也仍支持独立的 `interrupt` 控制命令。

当前采用 Push-to-Talk 显式 barge-in，可避免扬声器回声误触发自动打断。更自然的企业 VoiceAgent 还可以增加“用户一开口就打断”的全双工模式，但通常需要本地或服务端 VAD、回声消除和说话人判定共同完成。

---

## 8. 配置与密钥管理

项目遵循“`.env` 只保存核心私密内容，普通参数进入 Python 配置”的约束。

### 8.1 `.env` 中的私密变量

```dotenv
DASHSCOPE_API_KEY=
DASHSCOPE_WORKSPACE_ID=
DEEPSEEK_API_KEY=
ZHIPU_API_KEY=
```

| 变量 | 用途 | 是否敏感 |
|---|---|---:|
| `DASHSCOPE_API_KEY` | Fun-ASR 和 Qwen TTS 鉴权 | 是 |
| `DASHSCOPE_WORKSPACE_ID` | 阿里云百炼 Workspace 标识 | 是 |
| `DEEPSEEK_API_KEY` | DeepSeek API 鉴权 | 是 |
| `ZHIPU_API_KEY` | 智谱网络搜索鉴权 | 是 |

模型名、采样率、音色、Base URL、最大输出长度等非敏感参数位于 [`agent/config.py`](../agent/config.py)，便于代码审查和环境一致性管理。

> 安全提示：`.env` 不应提交到 Git，也不要在日志、截图或报错响应中输出 API Key。生产环境应使用云密钥管理服务、容器 Secret 或企业凭据平台动态注入。

---

## 9. 启动与运行

### 9.1 环境要求

- Python 3.11 或更高版本
- Node.js 20 或兼容版本
- 可用的现代浏览器，推荐 Chrome 或 Edge
- 可访问阿里云百炼、DeepSeek 和智谱 API 的网络
- 已正确填写项目根目录 `.env`

### 9.2 一键启动两个服务

在项目根目录执行：

```powershell
python .\start-all.py
```

脚本会同时启动：

| 服务 | 默认地址 |
|---|---|
| Vue 前端 | `http://127.0.0.1:5173/` |
| FastAPI 后端 | `http://127.0.0.1:8000/` |
| 健康检查 | `http://127.0.0.1:8000/api/health` |
| Voice WebSocket | `ws://127.0.0.1:8000/ws/voice` |

按 `Ctrl+C` 时，启动脚本会统一关闭前端和后端子进程。

### 9.3 冒烟检查

```powershell
python .\start-all.py --smoke-test
```

冒烟模式适合快速确认两个服务能否启动和监听端口，但不能代替真实麦克风、模型 API 和音频播放的端到端测试。

---

## 10. 当前实现的工程亮点

### 10.1 真正的端到端流式链路

从浏览器音频、ASR、LLM、TTS 到播放器均采用分片处理。系统不需要等待用户录完整段音频，也不需要等待 LLM 生成完整答案后才开始合成。

### 10.2 前后端目录清晰分离

所有前端代码位于 `ui/`，Agent 后端位于 `agent/`。两者只通过 WebSocket 协议通信，后续可以独立部署、测试和扩容。

### 10.3 供应商适配层隔离

ASR 与 TTS SDK 被限制在 `providers/` 中，DeepSeek 通过 LangChain 的标准 ChatModel 接口使用。未来替换模型时，不需要改变浏览器协议和大部分会话编排代码。

### 10.4 文本与音频双通道反馈

用户既能看到识别和回答文本，也能听到语音。这对调试、无障碍使用、内容审计和弱网降级都很重要。

### 10.5 Agent 能力不是固定问答

当前已接入网络搜索工具。采用相同模式还可以逐步加入知识库检索、订单查询、工单创建、内容推荐和 CRM 操作。

---

## 11. 测试与质量保障建议

VoiceAgent 的测试不能只验证接口返回 200，还需要覆盖音频、模型和时序。

### 11.1 测试金字塔

| 层次 | 重点 | 验证内容 |
|---|---|---|
| 单元测试 | 编解码、事件转换、配置、搜索结果格式化 | PCM16 边界值、空查询、异常回调 |
| 适配器测试 | 模拟供应商回调与断线 | ASR final、TTS audio delta、重连 |
| 协议测试 | WebSocket JSON/Binary 顺序 | 中断后不得继续播放旧音频 |
| 集成测试 | STT → Agent → TTS | 固定音频输入得到可播放输出 |
| 浏览器 E2E | 权限、录音、状态和播放 | Chrome 自动化 + 虚拟音频设备 |
| 人工体验测试 | 自然度、延迟、打断、噪声 | 不同口音、语速和网络环境 |

### 11.2 建议采集的性能指标

```mermaid
flowchart LR
    A["用户开始说话"] --> B["ASR 首个 partial"]
    B --> C["ASR final"]
    C --> D["LLM 首 token"]
    D --> E["TTS 首包音频"]
    E --> F["浏览器实际播放"]
```

| 指标 | 定义 | 价值 |
|---|---|---|
| ASR 首 partial 延迟 | 首个音频包到首个临时文本 | 衡量实时识别反馈速度 |
| 断句延迟 | 用户停止说话到 final 文本 | 直接影响轮次切换速度 |
| LLM TTFT | final 文本到首个 token | 衡量模型和 Agent 响应速度 |
| TTS 首包延迟 | 首段文本送入到首个音频包 | 衡量语音合成启动速度 |
| 端到端响应延迟 | 用户说完到听到回答 | 用户最敏感的体验指标 |
| 打断生效延迟 | 用户发起中断到声音停止 | 衡量对话自然程度 |
| CER/WER | 字符或词错误率 | 衡量 ASR 准确率 |
| 任务完成率 | 成功完成业务目标的会话比例 | 衡量 Agent 的业务价值 |
| 每分钟成本 | 模型、带宽和计算费用合计 | 衡量商业可持续性 |

目标值不应仅凭经验写死，应基于真实网络、用户语料、并发量和业务容忍度建立 P50、P95、P99 基线。

---

## 12. 当前 Demo 的边界与风险

以下内容是当前架构需要继续补齐的部分，而不是已经具备的生产能力。

| 领域 | 当前边界 | 企业化建议 |
|---|---|---|
| 会话状态 | 使用进程内检查点 | Redis/PostgreSQL 持久化，支持横向扩容 |
| 用户鉴权 | Demo 未建立完整身份体系 | OAuth/OIDC、JWT、租户和角色权限 |
| 连接治理 | 基础 WebSocket 生命周期 | 心跳、指数退避重连、连接限额、会话恢复 |
| 自动打断 | 以手动中断为主 | VAD、回声消除、声学打断检测 |
| 音频带宽 | 原始 PCM，简单可靠但带宽较高 | 评估 Opus/WebRTC，同时保留服务端解码 |
| 可观测性 | 基础日志 | Trace、Metrics、结构化日志、音频阶段时间戳 |
| 工具安全 | 单一搜索工具 | 工具权限、参数校验、审批、超时和审计 |
| 搜索安全 | 外部文本直接进入 Agent 上下文 | 提示词注入检测、来源白名单、可信度分级 |
| 数据保护 | 本地 Demo 级别 | 音频与文本分类、加密、脱敏、保存期限和删除机制 |
| 容灾 | 单进程和单供应商链路 | 多实例、熔断、降级、备用模型和区域容灾 |
| 质量评估 | 以人工体验为主 | 离线语料集、自动评测、线上抽样和回归门禁 |

### 12.1 需要重点关注的技术风险

- **半双工假象**：扬声器声音可能再次进入麦克风，导致 ASR 把 Agent 自己的声音识别为用户输入。
- **旧数据污染新轮次**：中断后晚到的 LLM 或 TTS 分片必须通过 `turn_id` 丢弃。
- **工具越权**：能回答问题不等于有权执行订单退款、发邮件或修改客户资料。
- **外部内容注入**：搜索结果和网页内容可能包含诱导 Agent 忽略系统规则的文本。
- **供应商限流**：ASR、LLM、TTS 任一环节限流都会破坏整条实时体验。
- **成本失控**：长会话、静音音频、无限工具循环和过长回答都会增加费用。

---

## 13. 企业级 VoiceAgent 目标架构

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

### 13.1 核心平台模块

| 模块 | 主要责任 |
|---|---|
| 实时媒体网关 | 管理海量长连接、音频编解码、限流、心跳和区域接入 |
| Session Orchestrator | 管理对话轮次、取消语义、状态机、超时和模型编排 |
| 模型路由 | 按语言、租户、成本、延迟和健康度选择 ASR/LLM/TTS |
| Agent Runtime | 提示词、记忆、工具调用、工作流和答案生成 |
| 工具网关 | 对业务工具做统一认证、授权、审计、限流和参数校验 |
| 知识平台 | 文档接入、切分、索引、检索、权限过滤和引用 |
| 策略中心 | 内容安全、隐私脱敏、工具风险等级和人工审批 |
| 可观测平台 | 串联一轮对话各阶段的指标、日志、Trace 和成本 |
| 评测平台 | 离线数据集、回归测试、线上反馈和模型 A/B 测试 |

### 13.2 安全与隐私数据流

```mermaid
flowchart LR
    AUDIO["原始音频"] --> CLASSIFY["数据分类与用户授权"]
    CLASSIFY --> TRANSIT["传输加密"]
    TRANSIT --> PROCESS["最小化处理"]
    PROCESS --> MASK["文本脱敏 / 敏感字段过滤"]
    MASK --> STORE{"是否需要保存？"}
    STORE -->|"否"| DELETE["处理后立即删除"]
    STORE -->|"是"| ENCRYPT["加密存储 + 租户隔离"]
    ENCRYPT --> RETENTION["保存期限与自动清理"]
    RETENTION --> AUDIT["访问审计与用户删除请求"]
```

企业需要根据所在行业和地区，由法务与安全团队确定用户告知、录音授权、数据跨境、保存期限和模型供应商数据条款。技术实现不能代替合规判断。

---

## 14. 企业落地路线图

### 阶段一：可用 Demo（当前阶段）

- 打通浏览器到 STT、Agent、TTS 的完整实时链路。
- 完成前后端分离和供应商适配器。
- 支持文本展示、语音播放、搜索工具和手动打断。
- 建立一键启动和最小冒烟验证。

### 阶段二：工程化基线

- 补充单元测试、协议测试和固定音频集成测试。
- 为所有事件加入 `session_id`、`turn_id`、`trace_id`。
- 增加结构化日志、阶段耗时指标和错误分类。
- 实现 WebSocket 重连、模型超时、重试、熔断和降级。
- 增加自动 VAD 打断以及回声处理。
- 将模型供应商配置抽象为可注入 Adapter。

### 阶段三：企业试点

- 接入企业身份、租户、角色和工具权限。
- 引入 Redis 会话状态和数据库审计。
- 接入一个明确业务场景，如售前咨询或内部知识问答。
- 建立真实语料评测集和业务完成率指标。
- 加入人工转接、敏感操作确认和失败兜底。
- 开展小流量灰度、成本测算和并发压测。

### 阶段四：生产平台化

- 拆分媒体网关、Agent Runtime、工具网关和评测平台。
- 支持多供应商路由、跨区域部署和自动容灾。
- 支持 Prompt、工作流、音色和知识库的版本管理。
- 建立运营控制台、实时质量看板和会话回放能力。
- 使用 A/B 测试持续优化延迟、自然度和任务完成率。

```mermaid
timeline
    title VoiceAgent 企业化演进
    阶段一：可用 Demo
        实时语音链路
        LangChain Agent
        搜索与手动打断
    阶段二：工程化
        测试与可观测性
        自动打断与重连
        超时、熔断和降级
    阶段三：企业试点
        身份与权限
        知识库和业务工具
        评测、灰度和压测
    阶段四：平台化
        多模型路由
        多区域容灾
        运营与持续优化
```

---

## 15. 典型企业应用场景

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

## 16. 架构的未来：三种路线协同

三明治、原生 Speech-to-Speech 和半级联不必成为平台级的单选题。成熟系统可以根据任务风险、自然度、审计要求和供应商健康状态动态路由：闲聊和情感陪伴走原生 S2S，高审计业务走三明治，需要语气理解但又必须控制播报内容时走半级联。

```mermaid
flowchart LR
    INPUT["用户实时音频"] --> INTENT["场景识别与策略路由"]
    INTENT -->|"闲聊、低风险、强调自然度"| S2S["Speech-to-Speech 实时模型"]
    INTENT -->|"业务操作、知识检索、需审计"| SANDWICH["STT → Agent → TTS"]
    INTENT -->|"理解语气、精确控制播报"| HALF["Realtime Model → 独立 TTS"]
    SANDWICH --> TOOLS["企业工具与知识库"]
    S2S --> OUTPUT["实时语音输出"]
    HALF --> OUTPUT
    TOOLS --> OUTPUT
    POLICY["统一身份、策略、审计和观测"] --> INTENT
    POLICY --> S2S
    POLICY --> HALF
    POLICY --> SANDWICH
```

当前项目的价值在于先把企业适配度更高的三明治架构做扎实。未来引入原生 S2S 或半级联时，现有的身份、工具、安全、会话、路由和可观测基础设施仍然可以复用；三明治链路也可以继续承担高风险任务和其他路线的可靠降级通道。

---

## 17. 后续优先级建议

如果下一步继续开发，建议按以下顺序推进：

1. **完善轮次标识与取消语义**：给每轮对话增加 `turn_id`，彻底隔离中断后的迟到数据。
2. **加入可观测性**：记录 ASR final、LLM 首 token、TTS 首包和实际播放时间。
3. **实现自动打断**：用户说话时自动停止 Agent 播放，并处理扬声器回声。
4. **增加可靠性**：为三类模型服务加入超时、有限重试、熔断和友好降级。
5. **建立测试集**：沉淀真实音频、期望识别结果、工具调用结果和回答评分。
6. **接入企业知识库**：回答必须携带来源，并按用户权限过滤文档。
7. **建设工具网关**：从只读搜索逐步扩展到受控业务操作。
8. **开展并发和成本测试**：用数据决定是否拆分媒体网关和 Agent 服务。

---

## 18. 总结

ZoraVoice 已经建立了一个结构清晰的实时语音 Agent 原型：浏览器负责音频采集和播放，FastAPI 管理双向 WebSocket，Fun-ASR 负责听懂用户，LangChain 与 DeepSeek 负责推理和工具调用，Qwen 双向 TTS 负责把文本连续转成语音。

选择三明治架构的核心收益是可控、可审计、可替换和容易连接企业工具。它的挑战是三段模型链路会叠加延迟，因此必须依靠端到端流式处理、精准断句、任务取消、自动打断和全链路观测持续优化。

从原型走向企业生产的关键，不只是继续增加模型能力，而是补齐身份权限、工具安全、数据治理、可观测性、评估体系、故障降级和多租户基础设施。完成这些工作后，该项目可以从单一语音聊天页面演进为支持客服、销售、知识助手、业务办理和智能硬件等多场景的 VoiceAgent 平台。

---

## 19. 官方资料与延伸阅读

| 主题 | 官方资料 |
|---|---|
| LangChain Voice Agent 架构 | [Voice agents](https://docs.langchain.com/oss/python/langchain/voice-agent) |
| LangChain 流式输出 | [Streaming](https://docs.langchain.com/oss/python/langchain/streaming) |
| 三种 Voice Pipeline 对比 | [LiveKit Pipeline types](https://docs.livekit.io/agents/models/pipelines/) |
| 阿里云实时语音识别 | [Fun-ASR 实时语音识别](https://help.aliyun.com/zh/model-studio/real-time-speech-recognition-user-guide) |
| 阿里云实时语音合成 | [Qwen 实时语音合成](https://help.aliyun.com/zh/model-studio/realtime-tts-user-guide) |
| Qwen TTS 双向交互 | [实时语音合成交互流程](https://help.aliyun.com/zh/model-studio/interactive-process-of-qwen-tts-realtime-synthesis) |
| DeepSeek 模型与兼容接口 | [DeepSeek Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing) |
| DeepSeek 工具调用 | [Tool Calls](https://api-docs.deepseek.com/guides/tool_calls) |
| 智谱网络搜索 | [Web Search](https://docs.bigmodel.cn/cn/guide/tools/web-search) |
| 浏览器音频处理 | [MDN AudioWorklet](https://developer.mozilla.org/en-US/docs/Web/API/Web_Audio_API/Using_AudioWorklet) |
| Vue 3 | [Vue Quick Start](https://vuejs.org/guide/quick-start.html) |

> 模型名称、接口参数、计费和地域可用性可能随供应商更新。正式部署前，应再次以对应平台的最新官方文档和控制台信息为准。
