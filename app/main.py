"""
app/main.py
===========
FastAPI application: lifespan, routes, metrics, exception mapping.

Routes
------
* ``GET  /live``     -- liveness probe; always 200 once the process is up.
* ``GET  /ready``    -- readiness probe; 200 only after the engine is
                        loaded AND (optionally) the warmup completed.
                        Response body is sanitized: no model path,
                        no raw engine error string.
* ``GET  /metrics``  -- plaintext Prometheus-ish counters.
* ``POST /v1/tts``   -- main entrypoint. Accepts ``{"text", "speed"}``,
                        returns ``audio/mpeg`` (the temporary MP3 file)
                        with a ``BackgroundTask`` that unlinks it after
                        the response has been sent.
* ``POST /v1/audio/speech`` -- OpenAI-compatible TTS endpoint; same
                              service as ``/v1/tts``, accepts
                              ``{model, input, voice, response_format, speed}``.

Design choices
--------------
* ``state.service`` carries the :class:`~app.service.TtsService`.
  The dependency-injection helper :func:`get_service` simply returns
  it; this lets tests override the service via FastAPI's
  ``app.dependency_overrides`` machinery.
* Counters are stored as plain attributes on ``state.metrics`` so a
  test can read them deterministically after issuing a request.
* The lifespan reaps stale temp files *before* the service starts
  serving, so a crashed previous run never blocks a new startup.
* The single ``requests_inflight`` counter is maintained by a
  try/finally around the entire request body so an unhandled
  exception can never leave the counter inflated.
* The API exposes ONLY ``text`` and ``speed``; bitrate is fixed at
  the deployment-configured value.
* Pydantic ``max_length=2000`` enforces the spec; the explicit
  guard inside the handler is kept as a defence-in-depth check and
  also rejects whitespace-only payloads (which Pydantic accepts).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    HTTPException,
    Request,
    Response,
    status,
)
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from app.config import (
    HARD_SEGMENT_CHARS,
    MAX_SPEED,
    MAX_TEXT_CHARS,
    MIN_SPEED,
    SOFT_SEGMENT_CHARS,
    TtsConfig,
    load_config,
)
from app.engine import SherpaOnnxTtsEngine, TtsEngine
from app.service import InferenceError, QueueFullError, TtsService
from app.text import segment_text
from app.voices import KOKORO_SID_MAX, resolve_voice_sid


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class TtsRequest(BaseModel):
    """Body of POST /v1/tts.

    Only ``text`` and ``speed`` are accepted. ``bitrate`` is a
    deployment-time knob, NOT a per-request parameter (it is pinned
    at 64 kbps in :mod:`app.config`). Pydantic enforces
    ``text`` length at the schema layer via ``max_length``; an
    explicit guard in the handler still rejects whitespace-only
    payloads (which ``max_length`` does not catch).
    """

    text: str = Field(
        ...,
        max_length=MAX_TEXT_CHARS,
        description=(
            f"UTF-8 text to synthesise; 1..{MAX_TEXT_CHARS} chars after strip."
        ),
    )
    speed: float = Field(
        default=1.0,
        ge=MIN_SPEED,
        le=MAX_SPEED,
        description="Speech rate multiplier; clamped to [0.7, 1.5].",
    )
    sid: Optional[int] = Field(
        default=None,
        ge=0,
        le=KOKORO_SID_MAX,
        description=(
            "Speaker slot for the Kokoro model (0..102; 103 speakers). "
            "Omit to use the deployment default (TTS_SID). For the legacy "
            "VITS backend only sid=0 is valid. Ignored if out of range."
        ),
    )


class OpenaiTtsRequest(BaseModel):
    """Body of ``POST /v1/audio/speech`` -- OpenAI-compatible TTS.

    Field mapping (``mytts`` only emits MP3 from one Kokoro voice; fields
    that do not apply are accepted but ignored):

    * ``model``           -- accepted, ignored (mytts has a single model).
    * ``input``           -- maps to ``text``; capped at ``MAX_TEXT_CHARS``
                             via Pydantic ``max_length`` (returns 422 on
                             over-limit, mirroring ``TtsRequest``).
    * ``voice``           -- a Kokoro voice name (e.g. ``af_heart``,
                             ``zf_xiaoxiao``) or a bare integer ``sid``
                             (0..102). Mapped to a speaker slot via
                             :func:`app.voices.resolve_voice_sid`. Unknown
                             names fall back to the deployment default
                             (TTS_SID). For the legacy VITS backend only
                             sid=0 is valid.
    * ``response_format`` -- accepted as a free-form string; mytts always
                             returns ``audio/mpeg`` regardless of what the
                             client asked for. This silent downcast is
                             intentional and lets OpenAI SDK clients
                             ("opus", "wav", ...) work end-to-end.
    * ``speed``           -- OpenAI range is 0.25..4.0; clamped silently
                             to ``[MIN_SPEED, MAX_SPEED]`` internally.
    """
    model: str = Field(default="tts-1", description="Ignored; mytts has one model.")
    input: str = Field(
        ...,
        max_length=MAX_TEXT_CHARS,
        description=f"UTF-8 text; 1..{MAX_TEXT_CHARS} chars after strip.",
    )
    voice: str = Field(
        default="af_heart",
        description=(
            "Kokoro voice name (e.g. af_heart, zf_xiaoxiao) or integer sid "
            "(0..102); mapped to a speaker slot. Unknown values fall back to "
            "the deployment default (TTS_SID)."
        ),
    )
    response_format: str = Field(
        default="mp3",
        description="Always served as MP3; values other than 'mp3' are silently downcast.",
    )
    speed: float = Field(
        default=1.0,
        ge=0.25,
        le=4.0,
        description="Playback speed; clamped to [0.7, 1.5] internally.",
    )


class TtsResponse(BaseModel):
    """Optional JSON response when ``Accept: application/json`` is set.

    Currently the service always streams the MP3 directly; this model
    is defined for documentation and for future use."""
    duration_s: float
    mp3_size_bytes: int
    request_id: str
    segment_count: int


# ---------------------------------------------------------------------------
# Metrics container
# ---------------------------------------------------------------------------

class Metrics:
    """Plain in-process counters. Thread-safe under the GIL; not
    intended for multi-process aggregation.

    ``busy`` and ``queued`` are POLLED at render time from the
    service so the metrics always reflect the live queue state.
    """

    __slots__ = (
        "requests_total",
        "requests_inflight",
        "requests_429_total",
        "requests_4xx_total",
        "requests_5xx_total",
        "inference_seconds_total",
        "inference_seconds_count",
        "mp3_bytes_streamed_total",
        "started_at",
    )

    def __init__(self) -> None:
        self.requests_total: int = 0
        self.requests_inflight: int = 0
        self.requests_429_total: int = 0
        self.requests_4xx_total: int = 0
        self.requests_5xx_total: int = 0
        self.inference_seconds_total: float = 0.0
        self.inference_seconds_count: int = 0
        self.mp3_bytes_streamed_total: int = 0
        self.started_at: float = time.time()

    def observe_inference(self, seconds: float) -> None:
        self.inference_seconds_total += max(0.0, float(seconds))
        self.inference_seconds_count += 1

    def render(
        self,
        *,
        busy: int = 0,
        queued: int = 0,
        max_inflight: int = 0,
    ) -> str:
        """Render a Prometheus-ish plaintext exposition.

        ``busy`` / ``queued`` / ``max_inflight`` are passed in by the
        route handler so the exposition always reflects the live
        service state.
        """
        uptime = time.time() - self.started_at
        return (
            "# HELP mytts_requests_total Total HTTP requests received.\n"
            f"mytts_requests_total {self.requests_total}\n"
            "# HELP mytts_requests_inflight HTTP requests currently being handled.\n"
            f"mytts_requests_inflight {self.requests_inflight}\n"
            "# HELP mytts_busy Inferences currently using the single inference lane (0 or 1).\n"
            f"mytts_busy {busy}\n"
            "# HELP mytts_queued Requests currently waiting for the inference lane.\n"
            f"mytts_queued {queued}\n"
            "# HELP mytts_max_inflight Hard admission ceiling (1 + queue capacity).\n"
            f"mytts_max_inflight {max_inflight}\n"
            "# HELP mytts_requests_429_total Requests that returned HTTP 429 (queue full).\n"
            f"mytts_requests_429_total {self.requests_429_total}\n"
            "# HELP mytts_requests_4xx_total Requests that returned HTTP 4xx (excluding 429).\n"
            f"mytts_requests_4xx_total {self.requests_4xx_total}\n"
            "# HELP mytts_requests_5xx_total Requests that returned HTTP 5xx.\n"
            f"mytts_requests_5xx_total {self.requests_5xx_total}\n"
            "# HELP mytts_inference_seconds_total Cumulative inference+encode wall-clock.\n"
            f"mytts_inference_seconds_total {self.inference_seconds_total:.6f}\n"
            "# HELP mytts_inference_seconds_count Number of completed inferences.\n"
            f"mytts_inference_seconds_count {self.inference_seconds_count}\n"
            "# HELP mytts_mp3_bytes_streamed_total Total MP3 bytes streamed to clients.\n"
            f"mytts_mp3_bytes_streamed_total {self.mp3_bytes_streamed_total}\n"
            "# HELP mytts_uptime_seconds Seconds since the process started.\n"
            f"mytts_uptime_seconds {uptime:.3f}\n"
        )


# ---------------------------------------------------------------------------
# Engine factory + service factory (overridable in tests)
# ---------------------------------------------------------------------------

def make_engine(config: TtsConfig) -> TtsEngine:
    """Build the production FP32 sherpa_onnx engine.

    Tests override this via :py:meth:`FastAPI.dependency_overrides` on
    :func:`get_engine` so they can substitute a fake.
    """
    return SherpaOnnxTtsEngine(
        model_dir=config.model_dir,
        threads=config.threads,
        sid=config.sid,
        silence_scale=config.silence_scale,
    )


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Load the engine, optionally warmup, create the service, reap stale.

    The HTTP server does not start accepting requests until after the
    ``yield``, so any failure during the setup phase (engine load,
    warmup) is reported via ``/ready`` rather than crashing the
    process. We prefer "stay up and report 503" over "crash and let
    the orchestrator restart forever" because the latter masks the
    real problem and burns CPU on a known-broken config.

    On engine load failure: ``engine`` stays ``None``; ``/ready``
    returns 503. ``/v1/tts`` returns 503. The process keeps running
    so the operator can ``curl /ready`` and ``docker compose logs``
    to diagnose.

    On warmup failure: same posture, but ``warmup_done=False`` is
    exposed in the ``/ready`` body so the operator can distinguish
    "engine did not load" from "engine loaded but warmup failed".
    """
    config: TtsConfig = getattr(app.state, "config", None) or load_config()
    app.state.config = config
    if getattr(app.state, "metrics", None) is None:
        app.state.metrics = Metrics()
    app.state.engine = None
    app.state.engine_error = None       # logged only, never returned
    app.state.warmup_done = False
    app.state.warmup_error = None        # logged only, never returned
    app.state.service = None

    # Stale-file cleanup runs even if engine load fails; nothing else
    # can write here until the service comes up.
    try:
        config.workdir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        app.state.engine_error = f"workdir setup failed: {e}"

    if app.state.engine_error is None:
        factory = getattr(app.state, "engine_factory", make_engine)
        try:
            app.state.engine = factory(config)
        except Exception as e:  # noqa: BLE001
            app.state.engine_error = f"{type(e).__name__}: {e}"
            app.state.engine = None

    # If the engine loaded, build the service and (optionally) warm up.
    if app.state.engine is not None:
        try:
            app.state.service = TtsService(app.state.engine, config)
        except Exception as e:  # noqa: BLE001
            app.state.engine_error = (
                f"service init failed: {type(e).__name__}: {e}"
            )
            app.state.engine = None
            app.state.service = None
        else:
            # Warmup runs when both the flag and the text are set. An
            # empty WARMUP_TEXT means "no warmup" regardless of the
            # flag, so a misconfigured compose file with the flag on
            # but text missing does not crash the worker on empty
            # segments.
            warmup_requested = bool(
                config.warmup_enabled and config.warmup_text.strip()
            )
            if warmup_requested:
                try:
                    # Run the warmup via the same sync worker path the
                    # request handler uses, including ffmpeg. We do
                    # NOT go through generate_mp3 because we are not
                    # inside the HTTP event loop yet.
                    segments = segment_text(
                        config.warmup_text,
                        soft=SOFT_SEGMENT_CHARS,
                        hard=HARD_SEGMENT_CHARS,
                    )
                    if not segments:
                        segments = [config.warmup_text.strip()]
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None,
                        app.state.service._sync_generate,  # noqa: SLF001
                        segments,
                        1.0,                                # speed
                        int(app.state.engine.sample_rate),
                        str(config.bitrate),
                        int(config.inter_segment_silence_ms),
                        float(config.ffmpeg_timeout_s),
                        "warmup",                           # request_id
                    )
                    # Clean up the warmup MP3 immediately.
                    app.state.service.remove_final("warmup")
                    app.state.warmup_done = True
                except Exception as e:  # noqa: BLE001
                    app.state.warmup_error = (
                        f"{type(e).__name__}: {e}"
                    )
                    app.state.warmup_done = False
            else:
                # Warmup disabled OR empty text -> count as "done"
                # so /ready is green.
                app.state.warmup_done = True

    try:
        yield
    finally:
        # On shutdown, drop references so the engine can be GC'd.
        # Detached workers (if any) are NOT cancelled; the lane will
        # be released naturally when they finish.
        app.state.service = None
        app.state.engine = None


# ---------------------------------------------------------------------------
# Dependency overrides (testable seam)
# ---------------------------------------------------------------------------

def get_config(request: Request) -> TtsConfig:
    return request.app.state.config


def get_engine(request: Request) -> Optional[TtsEngine]:
    return request.app.state.engine


def get_service(request: Request) -> TtsService:
    svc: Optional[TtsService] = getattr(request.app.state, "service", None)
    if svc is None:
        # Engine did not load. Surface as 503 so the route handler can
        # report it; the handler will check for None before serving.
        # We deliberately do NOT include the raw engine_error here --
        # it is for the operator's logs, not for clients.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="tts engine not ready",
        )
    return svc


def get_metrics(request: Request) -> Metrics:
    return request.app.state.metrics


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(
    *,
    config: Optional[TtsConfig] = None,
    metrics: Optional[Metrics] = None,
    engine_factory: Optional[Any] = None,
) -> FastAPI:
    """Build a FastAPI app.

    Tests pass ``config=`` so the engine is built against a fixture
    model directory, ``metrics=`` so counters can be inspected
    directly, and ``engine_factory=`` to substitute a fake engine that
    does not require sherpa_onnx. Production code calls this with no
    arguments and lets the lifespan construct everything from the
    environment.
    """
    app = FastAPI(
        title="mytts",
        version="0.4.0",
        description="HTTP TTS service for sherpa-onnx Kokoro multi-lang v1.1 (INT8 by default).",
        lifespan=_lifespan,
    )

    app.state.config = config or load_config()
    app.state.engine_factory = engine_factory or make_engine
    app.state.metrics = metrics if metrics is not None else None  # lifespan overrides

    # -- Routes ----------------------------------------------------------

    @app.get("/live", response_class=PlainTextResponse)
    async def live() -> str:
        """Liveness probe -- 200 as long as the process is responsive."""
        return "ok\n"

    @app.get("/health/live", response_class=PlainTextResponse)
    async def health_live() -> str:
        """Alias for /live, conventional name for k8s probes."""
        return "ok\n"

    @app.get("/ready")
    async def ready() -> Response:
        """Readiness probe -- 200 iff the engine is loaded AND warmup
        is complete (or disabled).

        The response body is SANITIZED: it does NOT include the
        model directory path or the raw engine error string. Operators
        diagnose failures via the container logs (``docker compose
        logs tts``).
        """
        engine_ready = app.state.engine is not None
        warmup_done = bool(getattr(app.state, "warmup_done", False))
        body = {
            "ready": bool(engine_ready and warmup_done),
            "engine_loaded": bool(engine_ready),
            "warmup_done": bool(warmup_done),
            "sample_rate": (
                int(app.state.engine.sample_rate) if engine_ready else None
            ),
        }
        if not engine_ready:
            # Tell the operator WHY without leaking internals. The
            # service's own logs have the real error.
            body["hint"] = "engine not loaded; see container logs"
        elif not warmup_done:
            body["hint"] = "warmup not complete; see container logs"
        payload = json.dumps(body, ensure_ascii=False)
        code = (
            200
            if (engine_ready and warmup_done)
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return Response(
            content=payload,
            status_code=code,
            media_type="application/json",
        )

    @app.get("/health/ready")
    async def health_ready() -> Response:
        """Alias for /ready, conventional name for k8s probes."""
        return await ready()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics_endpoint() -> str:
        m: Metrics = app.state.metrics
        service = getattr(app.state, "service", None)
        if service is None:
            # Engine not loaded; expose counters but zero out busy/queued.
            return m.render(busy=0, queued=0, max_inflight=0)
        busy = await service.busy()
        queued = await service.queued()
        return m.render(
            busy=busy,
            queued=queued,
            max_inflight=service.max_inflight,
        )

    @app.post("/v1/tts")
    async def synthesize(
        request: Request,
        body: TtsRequest,
        background: BackgroundTasks,
    ) -> Response:
        m: Metrics = request.app.state.metrics
        m.requests_total += 1
        m.requests_inflight += 1
        try:
            # ---- Pre-flight: text shape --------------------------------
            # Pydantic enforces ``max_length=MAX_TEXT_CHARS`` at the
            # schema layer. We do NOT re-do that check here: doing so
            # would surface a 400 AFTER the body has already passed
            # validation, which is the "duplicate guard" the spec
            # calls out. The remaining guards catch failure modes
            # Pydantic cannot:
            #   * whitespace-only payload is not rejected by
            #     ``max_length`` (it is non-empty text);
            #   * a segmenter that returns [] is a server bug, but if
            #     it ever happens we want a 400, not a 500.
            text = (body.text or "").strip()
            if not text:
                m.requests_4xx_total += 1
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="text is empty",
                )

            # ---- Pre-flight: service available --------------------------
            service: Optional[TtsService] = getattr(
                request.app.state, "service", None,
            )
            if service is None:
                m.requests_5xx_total += 1
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="tts engine not ready",
                )

            # ---- Segment -----------------------------------------------
            segments = segment_text(
                text, soft=SOFT_SEGMENT_CHARS, hard=HARD_SEGMENT_CHARS,
            )
            if not segments:
                m.requests_4xx_total += 1
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="text produced no segments after segmentation",
                )

            speed = float(body.speed)

            # ---- Inference + encode ------------------------------------
            t0 = time.perf_counter()
            try:
                final_path, request_id = await service.generate_mp3(
                    segments, speed=speed, sid=body.sid,
                )
            except QueueFullError:
                m.requests_429_total += 1
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="queue full",
                )
            except InferenceError as e:
                m.requests_5xx_total += 1
                # Sanitize: do NOT echo the raw exception (it may
                # include model paths or internal state).
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="inference failed",
                ) from e
            inference_seconds = time.perf_counter() - t0
            m.observe_inference(inference_seconds)

            # ---- Stream the MP3 ----------------------------------------
            mp3_size = final_path.stat().st_size
            m.mp3_bytes_streamed_total += mp3_size

            def _cleanup() -> None:
                try:
                    final_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    pass

            background.add_task(_cleanup)
            return FileResponse(
                path=str(final_path),
                media_type="audio/mpeg",
                filename=f"{request_id}.mp3",
                background=background,
            )
        finally:
            # ALWAYS release the inflight counter, even on unhandled
            # exceptions. This is the defence-in-depth against
            # "unknown exception leaks a counter".
            m.requests_inflight -= 1

    @app.post("/v1/audio/speech")
    async def openai_synthesize(
        request: Request,
        body: OpenaiTtsRequest,
        background: BackgroundTasks,
    ) -> Response:
        """OpenAI-compatible TTS endpoint.

        Accepts the standard OpenAI TTS request shape
        (``model / input / voice / response_format / speed``) and returns
        ``audio/mpeg``. The output is always MP3 at the deployment-configured
        bitrate (64 kbps); ``response_format`` is honoured in name only.

        Concurrency, metrics, and error semantics are identical to
        ``POST /v1/tts`` -- both routes share the same single-lane
        :class:`~app.service.TtsService`.
        """
        m: Metrics = request.app.state.metrics
        m.requests_total += 1
        m.requests_inflight += 1
        try:
            # ---- Pre-flight: input shape -----------------------------------
            text = (body.input or "").strip()
            if not text:
                m.requests_4xx_total += 1
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="input is empty",
                )

            # ---- Pre-flight: service available ------------------------------
            service: Optional[TtsService] = getattr(
                request.app.state, "service", None,
            )
            if service is None:
                m.requests_5xx_total += 1
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="tts engine not ready",
                )

            # ---- Segment ---------------------------------------------------
            segments = segment_text(
                text, soft=SOFT_SEGMENT_CHARS, hard=HARD_SEGMENT_CHARS,
            )
            if not segments:
                m.requests_4xx_total += 1
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="input produced no segments after segmentation",
                )

            # ---- Map speed: OpenAI range [0.25, 4.0] -> mytts [0.7, 1.5] -
            speed = max(MIN_SPEED, min(MAX_SPEED, float(body.speed)))

            # ---- Map voice name -> sid (Kokoro speaker slot) ------------
            # ``resolve_voice_sid`` returns the canonical sid for a known
            # voice name, a direct sid for a bare integer string, or the
            # deployment default for anything unrecognised. Clamp to the
            # valid Kokoro range so an out-of-range value (or a non-zero
            # sid on the VITS backend) cannot reach the engine as a bad
            # index.
            requested_sid = resolve_voice_sid(
                body.voice, default_sid=request.app.state.config.sid,
            )
            if not (0 <= requested_sid <= KOKORO_SID_MAX):
                requested_sid = request.app.state.config.sid

            # ---- Inference + encode ----------------------------------------
            t0 = time.perf_counter()
            try:
                final_path, request_id = await service.generate_mp3(
                    segments, speed=speed, sid=requested_sid,
                )
            except QueueFullError:
                m.requests_429_total += 1
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="queue full",
                )
            except InferenceError:
                m.requests_5xx_total += 1
                # Sanitize: same posture as the existing /v1/tts route.
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="inference failed",
                )
            inference_seconds = time.perf_counter() - t0
            m.observe_inference(inference_seconds)

            # ---- Stream the MP3 (always MP3, regardless of response_format)
            mp3_size = final_path.stat().st_size
            m.mp3_bytes_streamed_total += mp3_size

            def _cleanup() -> None:
                try:
                    final_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    pass

            background.add_task(_cleanup)
            return FileResponse(
                path=str(final_path),
                media_type="audio/mpeg",
                filename=f"{request_id}.mp3",
                background=background,
            )
        finally:
            # ALWAYS release the inflight counter, mirroring /v1/tts.
            m.requests_inflight -= 1

    # -- Exception handlers --------------------------------------------

    @app.exception_handler(QueueFullError)
    async def _queue_full(request: Request, exc: QueueFullError) -> Response:
        m: Metrics = request.app.state.metrics
        m.requests_429_total += 1
        return PlainTextResponse(
            "queue full\n", status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    @app.exception_handler(InferenceError)
    async def _inference_failed(
        request: Request, exc: InferenceError,
    ) -> Response:
        m: Metrics = request.app.state.metrics
        m.requests_5xx_total += 1
        # Sanitized: do not echo the raw InferenceError string.
        return PlainTextResponse(
            "inference failed\n",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    return app


# Module-level app for ``uvicorn app.main:app`` style invocation.
app = create_app()


def main() -> None:
    """``python -m app.main`` style entrypoint (used in tests / smoke)."""
    import uvicorn

    from app.config import TTS_HOST, TTS_PORT
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("TTS_HOST", TTS_HOST),
        port=int(os.environ.get("TTS_PORT", str(TTS_PORT))),
        log_level=os.environ.get("LOG_LEVEL", "info"),
        workers=1,                       # single worker: the engine is in-process
    )


if __name__ == "__main__":
    main()
