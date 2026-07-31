# API 文档

## 基础信息

| 项目 | 值 |
|---|---|
| 基础 URL | `http://<host>:8000` |
| 内容类型 | `application/json` |
| 音频格式 | `audio/mpeg`（MP3, 64 kbps, 24 kHz, mono） |
| 认证 | 无（内部服务，无认证） |

---

## 端点总览

| 方法 | 路径 | 描述 |
|---|---|---|
| `POST` | `/v1/audio/speech` | OpenAI 兼容的 TTS 接口 |
| `POST` | `/v1/tts` | 原始 TTS 接口（兼容旧客户端） |
| `GET` | `/live` | 存活检查 |
| `GET` | `/ready` | 就绪检查 |
| `GET` | `/health/live` | k8s 风格的存活检查别名 |
| `GET` | `/health/ready` | k8s 风格的就绪检查别名 |
| `GET` | `/metrics` | Prometheus 风格计数器 |

---

## POST /v1/audio/speech（OpenAI 兼容）

OpenAI TTS 协议兼容接口。内部降级为原始 TTS 引擎，始终返回 `audio/mpeg`（MP3），长度限制 2000 字符。

### 请求体

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `model` | string | 是 | — | 模型标识（如 `tts-1`, `tts-1-hd`），仅做接收，不影响逻辑 |
| `input` | string | 是 | — | 输入文本，最长 2000 字符 |
| `voice` | string | 否 | `af_heart` | Kokoro 音色名（如 `af_heart`、`zf_xiaoxiao`）或整数 sid 字符串（`0`..`102`）；映射到说话人槽位。未知名 / 越界回退到部署默认音色 `TTS_SID`。 |
| `response_format` | string | 否 | `mp3` | 请求的格式，**无论填什么值都返回 MP3**（静默降级） |
| `speed` | number | 否 | `1.0` | 语速，范围 `[0.25, 4.0]`（超出 `[0.7, 1.5]` 时被 clamp） |

### 响应

- **200 OK**: `Content-Type: audio/mpeg`，响应体为 MP3 二进制数据。
- **4xx / 5xx**: `Content-Type: application/json`，返回错误详情。

### 错误码

| 状态码 | 含义 |
|---|---|
| `400` | 输入为空或全空白 |
| `422` | 输入超过 2000 字符或 speed 超出 `[0.25, 4.0]` |
| `429` | 服务繁忙，队列已满 |
| `500` | 推理失败 |
| `503` | 引擎未就绪 |

### 示例

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "测试文本内容",
    "voice": "zf_xiaoxiao",
    "speed": 1.0
  }' \
  -o output.mp3
```

```bash
# 带所有可选字段
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tts-1",
    "input": "你好 world",
    "voice": "af_heart",
    "response_format": "opus",
    "speed": 1.2
  }' \
  -o output.mp3
```

---

## POST /v1/tts（原始接口）

兼容旧客户端的原始 TTS 接口。

### 请求体

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `text` | string | 是 | — | 输入文本，最长 2000 字符 |
| `speed` | number | 否 | `1.0` | 语速，范围 `[0.7, 1.5]` |
| `sid` | integer | 否 | 部署默认（`TTS_SID`） | 说话人槽位（Kokoro `0`..`102`，共 103 个）；省略则用 `TTS_SID`。越界返回 `422`。 |

### 响应

- **200 OK**: `Content-Type: audio/mpeg`，MP3 二进制数据。
- **4xx / 5xx**: JSON 错误详情。

### 错误码

| 状态码 | 含义 |
|---|---|
| `422` | `text` 超过 2000 字符，或 `speed` 超出 `[0.7, 1.5]`，或 `sid` 越界（不在 `0..102`） |
| `429` | 服务繁忙，队列已满 |
| `500` | 推理失败 |

### 示例

```bash
# 使用部署默认音色（TTS_SID）
curl -X POST http://localhost:8000/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "测试文本", "speed": 1.0}' \
  -o output.mp3

# 按说话人槽位直选中文女声（sid=48 对应 zf_xiaoxiao）
curl -X POST http://localhost:8000/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "测试文本", "speed": 1.0, "sid": 48}' \
  -o output.mp3
```

---

## 音色（Voices）

本服务基于 Kokoro multi-lang v1.1，提供 **103 个说话人槽位（`sid` 0..102）**，覆盖约 10 种语言。音色可通过两种途径指定：

1. **按名字（仅 OpenAI 端点 `/v1/audio/speech` 的 `voice` 字段）**：传入 Kokoro 具名音色，由 `app.voices.resolve_voice_sid` 映射到 `sid`。未知名回退到部署默认 `TTS_SID`。
2. **按整数槽位（两个端点均支持）**：`/v1/tts` 的 `sid` 字段，或 `/v1/audio/speech` 的 `voice` 传整数串（如 `"48"`）。整数 `sid` 始终权威且精确。

### 具名音色示例（sid 0..49）

> 下表为 `voices.bin` 前 50 个具名音色按官方顺序的映射。sid 50..102 为 multilingual 扩展嵌入，仅按整数选取。注意：名字→sid 映射依赖具体模型构建，**整数 `sid` 永远准确**；若需精确核对某名字对应的 sid，可在目标模型目录用上游 `kokoro` 包的 `VOICES` 元组确认。

| 语言 | 前缀 | 具名音色（示例） |
|---|---|---|
| 美式英语（女） | `af_` | alloy, aoede, bella, **heart**, jessica, kore, nicole, nova, river, sarah, sky |
| 美式英语（男） | `am_` | adam, echo, eric, fenrir, liam, michael, onyx, puck, santa |
| 英式英语（女） | `bf_` | alice, emma, isabella, lily |
| 英式英语（男） | `bm_` | daniel, fable, george, lewis |
| 西班牙 / 法 / 印地 / 意 / 日 / 巴西葡语 | `e_`/`f_`/`h_`/`i_`/`j_`/`p_` | 各语言均有男女多档（如 `ff_siwis`、`hf_alpha`、`jf_alpha`、`pf_dora`） |
| 中文普通话（女） | `zf_` | xiaobei, xiaoni, **xiaoxiao**(48), xiaoyi |
| 中文普通话（男） | `zm_` | yunjian, yunxi, yunxia, yunyang |

### 默认音色

未显式指定时，使用环境变量 `TTS_SID`（默认 `0`）对应的说话人。

---

## 健康检查

| 端点 | 返回 200 的条件 |
|---|---|
| `GET /live` | 服务进程正常运行 |
| `GET /ready` | 引擎已加载 **且** 预热完成（可选） |

### 示例

```bash
curl http://localhost:8000/ready
# {"ready": true, "engine_loaded": true, "warmup_done": true, "sample_rate": 24000}
```

---

## 监控 /metrics

返回当前服务运行状态的纯文本计数器。

```bash
curl http://localhost:8000/metrics
```

---

## 并发与限流

- 单线程推理（`asyncio.Lock`）
- 最大等待队列长度：9（含当前正在处理的一个）
- 第 10 个并发请求立即返回 `429`
- 客户端断开后不会取消推理

---

## 环境变量配置

| 变量 | 默认值 | 说明 |
|---|---|---|
| `TTS_HOST_PORT` | `8000` | 宿主机端口映射 |
| `THREADS` | `2` | ONNX 推理线程数 |
| `BITRATE` | `64k` | MP3 编码码率 |
| `FFMPEG_TIMEOUT_S` | `600` | ffmpeg 编码超时 |
| `TEMP_FILE_TTL_S` | `600` | 临时文件保留时间 |
| `WARMUP_ENABLED` | `0` | 是否开启预热 |
| `WARMUP_TEXT` | `""` | 预热文本 |
| `QUEUE_MAX_WAITING` | `8` | 最大等待队列数 |
| `TTS_SID` | `0` | 默认说话人 ID |
