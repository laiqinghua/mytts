# API 文档

## 基础信息

| 项目 | 值 |
|---|---|
| 基础 URL | `http://<host>:8000` |
| 内容类型 | `application/json` |
| 音频格式 | `audio/mpeg`（MP3, 64 kbps, 44.1 kHz, mono） |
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
| `voice` | string | 是 | — | 音色标识（如 `alloy`, `coral`, `echo`, `marin`, `cedar`），实际使用默认音色（sid=0） |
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
    "voice": "alloy",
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
    "voice": "alloy",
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

### 响应

- **200 OK**: `Content-Type: audio/mpeg`，MP3 二进制数据。
- **4xx / 5xx**: JSON 错误详情。

### 示例

```bash
curl -X POST http://localhost:8000/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "测试文本", "speed": 1.0}' \
  -o output.mp3
```

---

## 健康检查

| 端点 | 返回 200 的条件 |
|---|---|
| `GET /live` | 服务进程正常运行 |
| `GET /ready` | 引擎已加载 **且** 预热完成（可选） |

### 示例

```bash
curl http://localhost:8000/ready
# {"ready": true, "engine_loaded": true, "warmup_done": true, "sample_rate": 44100}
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
