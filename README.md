# mytts — sherpa-onnx Kokoro TTS (multi-lang v1.1)

> **DO NOT RUN THIS PROJECT LOCALLY.** Both Phase 0 (benchmark) and
> Phase 1 (HTTP service) are designed and validated to run only inside
> the **remote Ubuntu 22.04 x86_64 Docker** environment described
> below. Local execution is unsupported and may produce misleading
> numbers, fail to install wheels, or overwrite the model directory
> with the wrong ABI.

This repository contains two things on top of one image:

* **Phase 0 — benchmark harness.** Measures the **FP32** and **INT8**
  checkpoints of the `kokoro-int8-multi-lang-v1_1` sherpa-onnx model
  (auto-detected Kokoro backend; a legacy `vits-melo-tts-zh_en` VITS
  layout is also supported) for memory envelope, RTF, and MP3 output
  size. One-shot: `docker compose --profile benchmark run --rm benchmark`.

* **Phase 1 — long-running HTTP TTS service.** A FastAPI app built on
  the Kokoro int8 multi-lang backend (24000 Hz, 103 speakers, sid
  0..102). Exposes `POST /v1/tts`, `/live`, `/ready`,
  `/health/live`, `/health/ready`, `/metrics`. Single inference lane,
  single `asyncio.Lock` + admission queue, background temp-file
  cleanup. Starts via `docker compose up -d tts`.

Both share the model directory, the downloader, the build pipeline,
and the same image.

---

## 1. Prerequisites (host side)

* Docker Engine ≥ 24 with the `compose` plugin.
* Outbound HTTPS to `github.com` (to fetch the Kokoro model tarball).
  A Hugging Face fetch is no longer required -- the Kokoro int8 tarball
  ships a real `model.int8.onnx` (no Git LFS pointer stub).
* ~1.5 GB of free disk for the model + the Docker image + a few hundred
  MB of headroom for the `/reports` and `/tmp/mytts-tts` mounts.
* The `reports/` and `/tmp/mytts-tts` directories on the host must be
  owned by the user that will invoke `docker compose` (see §3).

---

## 2. One-time model download (host side)

The model is **mounted read-only** into the container; it is never
`COPY`-ed into the image.

```bash
# Default location: ./models/kokoro-int8-multi-lang-v1_1
./scripts/download_model.sh

# Or override the destination:
MODEL_DIR=/srv/models/kokoro-int8-multi-lang-v1_1 ./scripts/download_model.sh
```

The script is **idempotent** and tamper-aware: on every run it
re-hashes the model files and diffs against `.model.sha256`. On match
it exits 0 immediately; on mismatch it wipes and re-downloads. If the
manifest is missing it is regenerated and the script exits 0 (next run
will then verify against it).

### 2.1 Kokoro int8 has no LFS-pointer gotcha

Unlike the legacy `vits-melo-tts-zh_en` checkpoint, the Kokoro int8
tarball (`kokoro-int8-multi-lang-v1_1.tar.bz2`) ships a **real**
`model.int8.onnx` (~89 MiB) directly -- there is no Git LFS pointer
stub to work around, and no Hugging Face fallback fetch. The downloader
verifies the file set, recomputes a local per-file SHA-256 manifest
(`.model.sha256`), and checks `model.int8.onnx` against a minimum
size so a truncated download is caught.

If the download or size check fails, the script writes `unavailable`
to `.int8_status` under `MODEL_DIR` and exits non-zero. In that state:

* The TTS service (which defaults to `VARIANT=int8`) **fails** until the
  model is re-fetched.
* Re-running `scripts/download_model.sh` once network access is
  available will retry.

The downloader does **not** claim an official upstream checksum; the
saved `.sha256` and `.model.sha256` are local audit trails only.

---

## 3. Common host preparation

The benchmark container and the TTS service both run as the **host
user's UID:GID** (not as root, and not as the in-image `mytts` user).
This means every bind-mounted directory on the host must be owned by,
and writable as, that UID:GID.

```bash
# One-time, on the host (replace $(id -u)/$(id -g) if you need to):
mkdir -p reports /tmp/mytts-tts
chown -R "$(id -u)":"$(id -g)" reports /tmp/mytts-tts
```

If you skip this step the container exits very early with a clear
"reports directory is NOT writable" or "permission denied" error. Do
**not** use `chmod 0777` — the right fix is to give the directory to
the user that will run `docker compose`.

> **Why the explicit `HOST_UID/HOST_GID`?** The in-image default UID
> is 1001 (`mytts`), but the bind-mounted `./reports/` and
> `/tmp/mytts-tts` on the host are typically owned by your normal
> user (often 1000). The compose services set
> `user: "${HOST_UID:-1000}:${HOST_GID:-1000}"` so the container
> process runs as your host user, and `/app` is built with
> `chmod -R a+rX` so the dynamic UID can read the scripts.

---

## 4. Phase 0 — one-shot benchmark

```bash
# Build the image (one-time, ~minutes):
docker compose build benchmark

# Run the full Phase 0 driver (FP32 + INT8, 3 texts each):
HOST_UID=$(id -u) HOST_GID=$(id -g) \
  docker compose --profile benchmark run --rm benchmark

# Tweak knobs via env:
HOST_UID=$(id -u) HOST_GID=$(id -g) \
  THREADS=4 ITERATIONS=5 STABILITY_ITERATIONS=10 \
  docker compose --profile benchmark run --rm benchmark

# Run only one variant (e.g. skip INT8 if it is unavailable):
HOST_UID=$(id -u) HOST_GID=$(id -g) \
  VARIANT=fp32 docker compose --profile benchmark run --rm benchmark
```

The driver runs six (or three, if `VARIANT` is restricted)
configurations:

| Variant | Run name        | Text type       | Iterations source              |
| ------- | --------------- | --------------- | ------------------------------ |
| fp32    | `short_zh`      | short Chinese   | `ITERATIONS` (default 3)       |
| fp32    | `mixed_zh_en`   | mixed ZH/EN     | `ITERATIONS` (default 3)       |
| fp32    | `stability_long`| long paragraph  | `STABILITY_ITERATIONS` (5)     |
| int8    | `short_zh`      | short Chinese   | `ITERATIONS` (default 3)       |
| int8    | `mixed_zh_en`   | mixed ZH/EN     | `ITERATIONS` (default 3)       |
| int8    | `stability_long`| long paragraph  | `STABILITY_ITERATIONS` (5)     |

Output lands in `./reports/` on the host: one JSON report per row
plus the MP3 artefacts referenced from each report. Warmup MP3s are
deleted immediately after encoding.

### 4.1 Report schema, exit codes, and acceptance thresholds

See [§6 — Phase 0 reference](#6-phase-0-reference) at the bottom of
this document. The benchmark report schema, exit codes, and the
`< 1 GiB` per-variant ceiling are unchanged from Phase 0.

---

## 5. Phase 1 — long-running HTTP TTS service

### 5.1 Build and start

```bash
# Build the tts image (one-time, ~minutes):
docker compose build tts

# Start the long-running service in the background:
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d tts

# Confirm it came up healthy:
docker compose ps tts
docker compose logs --tail=50 tts
curl -sS http://localhost:8000/live
curl -sS http://localhost:8000/ready | python3 -m json.tool
```

The `tts` service uses the same image as `benchmark` but overrides the
default CMD with `uvicorn app.main:app --host 0.0.0.0 --port 8000
--workers 1`. **Single worker is required** — the sherpa_onnx engine
is in-process state and cannot be safely shared across worker
processes.

### 5.2 Send a request

```bash
# Minimal: just text, default speed 1.0
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "你好世界"}' \
     --output /tmp/out.mp3
file /tmp/out.mp3
mpv /tmp/out.mp3     # or: afplay /tmp/out.mp3  /  vlc /tmp/out.mp3
```

```bash
# With speed in [0.7, 1.5]
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "今天的 conference 很成功。Next step 是 deployment。",
          "speed": 1.2}' \
     --output /tmp/out.mp3
```

```bash
# Long input (~500 chars). The segmenter splits at ~100 / hard 150
# chars and concatenates PCM into one ffmpeg invocation -> one MP3.
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     --data-binary @long.json \
     --output /tmp/out.mp3
```

`long.json` example:

```json
{
  "text": "在人工智能领域，深度学习已经取得了显著的进展。今天我们来讨论一下自然语言处理的最新趋势，以及大语言模型在各个行业中的应用前景。",
  "speed": 1.0
}
```

### 5.3 Inspect health and metrics

```bash
# Liveness probe (always 200 once uvicorn is up):
curl -sS -i http://localhost:8000/live
curl -sS -i http://localhost:8000/health/live    # k8s convention alias

# Readiness probe (200 iff engine loaded AND warmup complete; 503 otherwise).
# The response body is sanitized: no model path, no internal exception text.
curl -sS -i http://localhost:8000/ready
curl -sS -i http://localhost:8000/health/ready   # k8s convention alias

# Prometheus-ish metrics (includes busy / queued / max_inflight):
curl -sS http://localhost:8000/metrics
```

The readiness probe is the one Docker's `HEALTHCHECK` directive uses.
On a 1.9 GiB VPS the engine load + warmup can take more than 30 s;
`start_period: 60s` in `docker-compose.yml` is intentional.

### 5.4 Logs and shutdown

```bash
# Tail logs (uvicorn access + error):
docker compose logs -f tts

# Tail only error-level output:
docker compose logs -f --log-level ERROR tts

# Stop the service:
docker compose down

# Stop and remove the named container + the default network:
docker compose down --remove-orphans
```

### 5.5 Manual listening test (人工试听)

```bash
# Synthesise and play in one go (macOS):
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "今天天气很好，我们一起去公园散步吧。"}' \
     | afplay -

# Linux with mpv:
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "今天天气很好，我们一起去公园散步吧。"}' \
     | mpv -

# Linux with ffmpeg's aplay-style pipe:
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "今天天气很好，我们一起去公园散步吧。"}' \
     -o /tmp/out.mp3 && mpv /tmp/out.mp3
```

### 5.6 Request / response contract

`POST /v1/tts`

Request body:

```json
{
  "text": "string, UTF-8, 1..2000 chars after strip (Pydantic max_length=2000)",
  "speed": 0.7..1.5  (default 1.0),
  "sid": 0..102  (optional, default: deployment TTS_SID; Kokoro speaker slot)
}
```

`text` and `speed` are required-position semantics; `sid` is an
**optional** speaker slot for the Kokoro model (0..102, 103 speakers).
Omit it to use the deployment default (`TTS_SID`). Out-of-range `sid`
is rejected with `422`. Bitrate remains a server-side deployment knob
pinned at 64 kbps; clients cannot override it via the request body
(Pydantic's default extra-field behaviour ignores the field, and the
encode still uses 64k).

Responses:

| Status | When                                                                                 |
| -----: | ------------------------------------------------------------------------------------ |
|    200 | OK. Body is the MP3 file (`Content-Type: audio/mpeg`).                              |
|    400 | Empty / whitespace-only `text`, or `text` longer than 2000 chars (defence-in-depth). |
|    422 | Pydantic validation: missing `text`, `speed` outside `[0.7, 1.5]`, `text > 2000`, `sid` outside `[0, 102]`. |
|    429 | Queue full: `active + waiting >= max_inflight`. Returned IMMEDIATELY (no waiting).   |
|    500 | ffmpeg / engine failure. The body is sanitized: no internal exception text.         |
|    503 | Engine did not load, or warmup failed. The body is sanitized: no model path.         |

The 429 is back-pressure, NOT a wait-timeout. The service is single-lane
(1 active inference at a time) and admits up to
`1 + QUEUE_MAX_WAITING` total in-flight requests; the next one is
rejected immediately. Clients should treat 429 as a "slow down" signal
and retry with jitter.

The 500 / 503 bodies are intentionally short ("inference failed" /
"tts engine not ready"). The full error -- model path, native stack,
sherpa_onnx error string -- is in the container logs only. This is to
avoid leaking internal topology to unauthenticated callers.

### 5.6.1 OpenAI-compatible endpoint (`POST /v1/audio/speech`)

For clients written against the OpenAI TTS API (`openai.audio.speech.create`)
the service also exposes an OpenAI-shaped endpoint at `/v1/audio/speech`.

Request body (only `input` is required; `speed` default is 1.0):

| Field            | Type   | Default   | Notes                                               |
| ---------------- | ------ | --------- | --------------------------------------------------- |
| `model`          | string | `tts-1`   | Accepted, ignored (single Kokoro model).             |
| `input`          | string | required  | ≤ 2000 UTF-8 chars.                                 |
| `voice`          | string | `af_heart`| Kokoro voice name (e.g. `af_heart`, `zf_xiaoxiao`) or integer `sid` (0..102); mapped to a speaker slot via `app.voices.resolve_voice_sid`. Unknown names fall back to `TTS_SID`. |
| `response_format`| string | `mp3`     | Accepted; output is always `audio/mpeg` MP3.        |
| `speed`          | number | `1.0`     | Range `[0.25, 4.0]`; clamped to `[0.7, 1.5]` silently. |

Response: `200 audio/mpeg` (raw MP3 bytes), same as `/v1/tts`. Error
status codes (`400`, `422`, `429`, `500`, `503`) match the `/v1/tts`
endpoint.

Example:

```bash
# Named voice (resolves to a sid via app.voices)
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"你好世界","voice":"af_heart","response_format":"mp3","speed":1.0}' \
  --output out.mp3

# Chinese female voice by name
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"你好世界","voice":"zf_xiaoxiao","speed":1.0}' \
  --output out.mp3

# Or pick a speaker slot directly on /v1/tts (0..102)
curl -X POST http://localhost:8000/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好世界","speed":1.0,"sid":48}' \
  --output out.mp3
```

### 5.6.2 Voices (音色)

The service is built on **Kokoro multi-lang v1.1**, which exposes
**103 speaker slots (`sid` 0..102)** spanning roughly 10 languages.
A voice is specified in one of two ways:

1. **By name** -- only on the OpenAI-compatible endpoint
   `POST /v1/audio/speech` via the `voice` field. A Kokoro named voice
   (e.g. `af_heart`, `zf_xiaoxiao`) is resolved to a `sid` by
   `app.voices.resolve_voice_sid`. Unknown names fall back to the
   deployment default `TTS_SID` (they do **not** return 422).
2. **By integer slot** -- on **both** endpoints:
   * `POST /v1/tts` takes an `sid` integer field (`0..102`);
   * `POST /v1/audio/speech` accepts an integer `voice` string
     (e.g. `"48"`).
   The integer `sid` is always authoritative and exact.

#### Named voices (sid 0..49)

The first 50 entries of `voices.bin` carry the well-known published
names, in the canonical Kokoro `VOICES` order. `sid` 50..102 are
multilingual v1.1 extension embeddings selectable by integer index
only.

> **Integer `sid` is always authoritative.** The name→sid table below
> depends on the exact model build. If a future build reorders
> `voices.bin`, the names may shift, but integer selection still hits
> the real embedding. To verify a name's `sid` against a specific
> checkout, run the upstream `kokoro` package's `VOICES` tuple or
> `speech kokoro --list-voices` against that model directory.

| Language | Prefix | Named voices (sid) |
| --- | --- | --- |
| American English (female) | `af_` | alloy(0), aoede(1), bella(2), **heart(3)**, jessica(4), kore(5), nicole(6), nova(7), river(8), sarah(9), sky(10) |
| American English (male) | `am_` | adam(11), echo(12), eric(13), fenrir(14), liam(15), michael(16), onyx(17), puck(18), santa(19) |
| British English (female) | `bf_` | alice(20), emma(21), isabella(22), lily(23) |
| British English (male) | `bm_` | daniel(24), fable(25), george(26), lewis(27) |
| Spanish (female) | `ef_` | dora(28) |
| Spanish (male) | `em_` | alex(29), santa(30) |
| French | `ff_` | siwis(31) |
| Hindi (female) | `hf_` | alpha(32), beta(33) |
| Hindi (male) | `hm_` | omega(34), psi(35) |
| Italian (female) | `if_` | sara(36) |
| Italian (male) | `im_` | nicola(37) |
| Japanese (female) | `jf_` | alpha(38), gongitsune(39), nezumi(40), tebukuro(41) |
| Japanese (male) | `jm_` | kumo(42) |
| Brazilian Portuguese (female) | `pf_` | dora(43) |
| Brazilian Portuguese (male) | `pm_` | alex(44), santa(45) |
| Mandarin Chinese (female) | `zf_` | xiaobei(46), xiaoni(47), **xiaoxiao(48)**, xiaoyi(49) |
| Mandarin Chinese (male) | `zm_` | (no published name; select by integer `sid` in 50..102) |

#### Default voice

When no voice is specified, the speaker is taken from the `TTS_SID`
environment variable (default `0` → `af_alloy`). Note a subtle
endpoint difference:

* `POST /v1/tts` with no `sid` → deployment default `TTS_SID`
  (default `0`, i.e. `af_alloy`).
* `POST /v1/audio/speech` with no `voice` → `af_heart` (sid 3), because
  the Pydantic default is filled in before `resolve_voice_sid` runs.

If you suspect a wrong voice, first check which endpoint the client
hit.

### 5.7 Concurrency model (single-lane, queue-bounded)

The service enforces a hard single-lane invariant on the sherpa_onnx
engine:

* At any moment at most ONE inference call is in flight.
* Up to `QUEUE_MAX_WAITING` (default 8) additional requests wait in a
  FIFO queue for the lane.
* The `(max_waiting + 1)`-th request is rejected IMMEDIATELY with
  HTTP 429, with NO wait. There is no "wait for the queue to drain"
  timeout -- waiting is not the design.
* The model itself is NOT cancellable (the native sherpa_onnx call
  cannot be interrupted). The only bounded wait is the ffmpeg
  subprocess finalisation (`FFMPEG_TIMEOUT_S`, default 60 s). Long
  requests are the responsibility of the client / reverse proxy.
* If a client disconnects while its request is in the queue or
  running, the worker keeps going and the lane stays held. This is
  the *correct* behaviour: it prevents parallel inference, which
  would happen if the lane were released on cancellation while the
  worker thread was still using the engine.

### 5.8 Inter-segment silence

After every text segment the worker writes `INTER_SEGMENT_SILENCE_MS`
milliseconds of zero PCM (default 100 ms) to the same ffmpeg stdin
pipe. This prevents the audible "segments glued back-to-back" effect
on long inputs. The silence is encoded as part of the same MP3; no
extra ffmpeg invocation is needed.

### 5.9 Configuration

| Env var                      | Default            | Effect                                                                  |
| ---------------------------- | ------------------ | ----------------------------------------------------------------------- |
| `THREADS`                    | `2`                | sherpa_onnx CPU threads; must be `>= 1`.                                |
| `BITRATE`                    | `64k`              | MP3 bitrate (libmp3lame). NOT exposed to the API.                       |
| `FFMPEG_TIMEOUT_S`           | `60`               | ffmpeg subprocess finalisation timeout. The only bounded wait.         |
| `QUEUE_MAX_WAITING`          | `8`                | Max requests waiting in the queue. `(9+)` -> HTTP 429 immediately.      |
| `INTER_SEGMENT_SILENCE_MS`   | `100`              | Silence between segments in ms (0 disables).                            |
| `WARMUP_ENABLED`             | `0` (false)        | Run a short warmup at startup before accepting requests.                |
| `WARMUP_TEXT`                | `今天天气很好。`     | The text used for the warmup.                                           |
| `TEMP_FILE_TTL_S`            | `600`              | Stale `*.tmp.mp3` reaped on startup after this age.                     |
| `TTS_SID`                    | `0`                | Speaker id; Kokoro v1.1 has 103 speakers (sid 0..102).                   |
| `TTS_SILENCE_SCALE`          | `0.2`              | VITS silence_scale via GenerationConfig (Kokoro ignores it).            |
| `TTS_WORKDIR`                | `/tmp/mytts-tts`   | Per-request scratch directory.                                          |
| `TTS_HOST_PORT`              | `8000`             | Host port mapping (compose `ports:`).                                   |
| `OMP_NUM_THREADS`            | `THREADS`          | OpenMP thread pool size.                                                |

The container's memory and CPU caps live in `docker-compose.yml`:

* `mem_limit: 1g`, `memswap_limit: 2g` — the hard `< 1 GiB` RSS
  ceiling from Phase 0 is enforced as a hard cap; swap is allowed
  up to 2 GiB so a transient page-fault storm doesn't OOM-kill.
* No `cpus:` cap — Docker rejects `cpus` values larger than the host
  CPU count, so a hard pin to `3.0` would refuse to start on a 2-CPU
  host. CPU usage is bounded by the `THREADS` env var instead (default
  `2`), which caps sherpa_onnx internal threads; the host scheduler
  handles the rest.

The `HEALTHCHECK` uses `/ready` (not `/live`), with `start_period:
60s`. This is because the engine load + the optional Chinese warmup
together can take more than the default 30 s grace period on a
small VPS. Docker will not mark the container unhealthy during the
`start_period`, even if `/ready` is still returning 503.

### 5.10 Phase 0 benchmark on the same image

The `benchmark` profile is unchanged. To run the Phase 0 one-shot
benchmark on the same image:

```bash
HOST_UID=$(id -u) HOST_GID=$(id -g) \
  docker compose --profile benchmark run --rm benchmark
```

The `tts` and `benchmark` services share the image; their writes
go to disjoint bind mounts (`/tmp/mytts-tts` vs `/reports`) so they
can be used side-by-side without conflict.

### 5.11 Manual test flow (人工测试)

```bash
# 1) Bring up the service in the background.
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d --build tts

# 2) Wait for /ready.
for i in $(seq 1 60); do
  if curl -sSf http://localhost:8000/ready > /dev/null 2>&1; then
    echo "ready after ${i}s"
    break
  fi
  sleep 1
done

# 3) Quick health dump.
curl -sS http://localhost:8000/ready   | python3 -m json.tool
curl -sS http://localhost:8000/metrics | head -20

# 4) Synthesise a short sample and play it (macOS).
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "今天天气很好，我们一起去公园散步吧。"}' \
     -o /tmp/out.mp3
afplay /tmp/out.mp3

# 5) Test speed outside the centre.
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d '{"text": "今天的 conference 很成功。", "speed": 1.3}' \
     -o /tmp/fast.mp3
afplay /tmp/fast.mp3

# 6) Long input -- exercises the segmenter + inter-segment silence.
curl -sS -X POST http://localhost:8000/v1/tts \
     -H 'Content-Type: application/json' \
     -d "$(python3 -c 'import json; print(json.dumps({"text": "在人工智能领域，深度学习已经取得了显著的进展。" * 5, "speed": 1.0}))')" \
     -o /tmp/long.mp3
afplay /tmp/long.mp3

# 7) Over the rate limit: 10 concurrent requests; expect one or more 429s.
for i in $(seq 1 10); do
  curl -sS -o /dev/null -w "%{http_code}\n" \
       -X POST http://localhost:8000/v1/tts \
       -H 'Content-Type: application/json' \
       -d '{"text": "你好"}' &
done
wait

# 8) Watch the log stream for any 500/503 (there should be none).
docker compose logs --tail=200 tts | grep -E ' 5[0-9][0-9] '

# 9) Stop the service.
docker compose down
```

---

## 6. Phase 0 reference

### 6.1 Report schema

Every JSON report has the same top-level shape:

```json
{
  "schema_version": 2,
  "status": "ok",
  "error": null,
  "config":  { "variant": "fp32", "threads": 2, "iterations": 3,
               "warmup": 1, "speed": 1.0, "silence_scale": 0.2,
               "keep_warmup_mp3": false, ... },
  "model":   { "onnx_path": "...", "sample_rate": 24000,
               "load_time_s": 1.23 },
  "memory":  { "rss_before_load_bytes": 12345678,
               "rss_after_load_bytes":  45678901,
               "rss_before_runs_bytes": 45678901,
               "rss_after_runs_bytes":  50123456,
               "rss_peak_bytes":        52345678,
               "scope": "python_process_only",
               "scope_note": "..." },
  "iterations": [
    { "idx": 0, "generation_time_s": 0.42, "encode_time_s": 0.03,
      "audio_samples": 92480, "audio_duration_s": 2.10,
      "rtf": 0.20, "mp3_path": ".../fp32_iter000_..._.mp3",
      "mp3_size_bytes": 17342, "rss_after_bytes": 50123456,
      "kept_mp3": true },
    ...
  ],
  "summary": { "iterations": 3, "median_generation_time_s": 0.43,
               "mean_rtf": 0.21, "median_rtf": 0.20,
               "min_rtf": 0.19, "max_rtf": 0.22,
               "median_audio_duration_s": 2.10, "total_mp3_bytes": 52026 }
}
```

`rtf = tts_time / audio_duration` (lower is faster; `< 1.0` means
faster than real-time).

### 6.2 Exit codes

| Exit code | Meaning                                                                 |
| --------: | ----------------------------------------------------------------------- |
| 0         | Success (all iterations completed, report written).                     |
| 2         | Empty input text.                                                       |
| 3         | Model files missing or invalid (LFS pointer, truncated, wrong files).  |
| 4         | `OfflineTts` model load failed.                                         |
| 5         | At least one timed iteration failed; a partial report may have been written. |
| 6         | The output directory is not writable (host `reports/` permission issue). |

### 6.3 Acceptance thresholds

A run is considered **PASS** when **all** of the following hold for
every report under `./reports/`:

| # | Check                                                                 | Threshold                              |
| - | --------------------------------------------------------------------- | -------------------------------------- |
| 1 | `status` is `"ok"`                                                   | required                               |
| 2 | `summary.iterations == config.iterations`                            | exact                                  |
| 3 | Every iteration's `mp3_path` exists and `mp3_size_bytes > 0`         | required                               |
| 4 | `model.sample_rate > 0`                                              | required                               |
| 5 | Median RTF for the **stability** run (both variants)                 | `< 1.0` (faster than real-time; *performance goal*) |
| 6 | `rss_peak_bytes` for **every variant, every run**                    | **`< 1.0 GiB` (1_073_741_824 bytes) — *hard memory ceiling*** |
| 7 | `load_time_s` is finite and `> 0`                                     | required                               |
| 8 | Every iteration has `audio_duration_s > 0` and `generation_time_s > 0` | required                              |
| 9 | `error` is `null`                                                     | required                               |
|10 | (INT8 only) `MODEL_DIR/.int8_status == "ok"` before the run           | required                               |

Operational memory targets (design envelope; not part of the
pass/fail gate):

| Tier                                      | Target    | Notes                                   |
| ----------------------------------------- | --------- | --------------------------------------- |
| Steady-state resident set (after warmup)  | `≤ 500 MiB` | TTS model loaded and idle.              |
| Normal-peak resident set                  | `≤ 800 MiB` | During an iteration's TTS + encode call. |

#### Container-wide memory caveat

`memory.rss_peak_bytes` is sourced from
`resource.getrusage(RUSAGE_SELF).ru_maxrss`, which only covers the
**Python process**. It does NOT cover ffmpeg subprocess memory nor
the container / cgroup as a whole. For a full container-level number
on the remote host:

```bash
docker stats --no-stream <container_id>
cat /sys/fs/cgroup/system.slice/docker-<id>.scope/memory.peak
```

The `< 1 GiB` ceiling must be cross-checked against that
container-wide number. The report records the scope explicitly in
`memory.scope = "python_process_only"` plus `memory.scope_note`.

---

## 7. Local execution is forbidden

Do **not** run any of these on a developer machine:

* `pip install sherpa-onnx==1.13.4 sherpa-onnx-bin==1.13.4`
* `python scripts/benchmark_model.py ...`
* `bash scripts/run_phase0.sh`
* `uvicorn app.main:app`
* `pytest` (outside the container)

Reasons:

* `sherpa-onnx-bin` ships a **manylinux** wheel; macOS will not get
  a matching binary and ARM Linux will pick the wrong one.
* Numbers from a non-Ubuntu / non-x86_64 host are not comparable to
  the production target.
* The benchmark writes to `/reports`; the TTS service writes to
  `/tmp/mytts-tts`. Locally those paths will silently resolve to
  `/reports` and `/tmp/mytts-tts` at the host root.

The benchmark image ships with `pytest` installed (via the `dev`
extra). To smoke-test the pure-logic helpers without a model:

```bash
docker compose --profile benchmark run --rm benchmark \
  python -m pytest -q /app/tests
```

(The image's `CMD` is the phase-0 driver, so this command line
**replaces** it for the duration of the run; there is no ENTRYPOINT
that would otherwise swallow the `python -m pytest` argument.)

The same pytest invocation also works inside the `tts` service
container — both services share the same image:

```bash
docker compose run --rm tts python -m pytest -q /app/tests
```

---

## 8. Layout

```
.
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .dockerignore
├── .gitignore
├── README.md
├── app/
│   ├── __init__.py
│   ├── config.py            # constants + env-var overrides
│   ├── text.py              # pure text segmentation
│   ├── engine.py            # sherpa_onnx.OfflineTts wrapper (Kokoro multi-lang v1.1 / VITS)
│   ├── service.py           # single-lane queue + ffmpeg glue
│   └── main.py              # FastAPI app: routes, lifespan, metrics
├── scripts/
│   ├── download_model.sh        # host-side model fetcher
│   ├── benchmark_model.py       # Phase 0 benchmark CLI
│   └── run_phase0.sh            # container-internal benchmark driver
└── tests/
    ├── conftest.py                  # adds scripts/ to sys.path
    ├── test_benchmark_logic.py      # pure-logic tests for Phase 0
    ├── test_app_text.py             # pure-logic tests for the segmenter
    ├── test_app_engine.py           # engine wiring (fake sherpa_onnx module)
    ├── test_app_service.py          # queue + ffmpeg glue (fake engine + fake Popen)
    └── test_app_api.py              # FastAPI TestClient end-to-end with fakes
# mytts
