"""
app/config.py
=============
Static configuration + env-var overrides for the Phase 1 TTS service.

Every value the operator might want to tune lives here so the rest of
the package can import plain constants. Override sources (highest first):

    1. constructor argument (tests)
    2. environment variable (production)
    3. module default

The engine supports two sherpa-onnx backends, selected automatically at
load time by inspecting the model directory:

    * ``kokoro``  -- ``kokoro-int8-multi-lang-v1_1`` (or FP32 variant).
                   Detected by the presence of ``voices.bin``.
                   Has 103 speakers; ``sid`` selects one (0..102).
    * ``vits``    -- ``vits-melo-tts-zh_en`` (legacy). Detected by
                   ``lexicon.txt`` / ``phone.fst`` without ``voices.bin``.
                   Single speaker (sid=0).

``MODEL_DIR`` points at the extracted directory; ``variant`` selects the
ONNX precision (``fp32`` or ``int8``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Hard product constraints. Do NOT change without re-reading the spec.
# ---------------------------------------------------------------------------

#: Maximum characters accepted in a single /v1/tts request body.
#: This is also enforced at the Pydantic layer; the constant is kept
#: here so the service layer and the schema layer can agree.
MAX_TEXT_CHARS = 2000

#: Inclusive range for the ``speed`` request parameter.
MIN_SPEED = 0.7
MAX_SPEED = 1.5

#: Soft segment target. The segmenter tries to break around here.
SOFT_SEGMENT_CHARS = 100

#: Hard segment ceiling. No segment may ever exceed this length.
HARD_SEGMENT_CHARS = 150

#: Bitrate for the ffmpeg encode. Pinned at 64k mono per the spec and
#: NOT exposed to the request body -- the API only accepts ``text`` and
#: ``speed``; bitrate is a server-side deployment knob.
MP3_BITRATE = "64k"
MP3_CHANNELS = 1   # mono

#: Default ONNX precision. The container runs the INT8 checkout of the
#: model by default (smaller working set, well inside the 1 GiB cap).
DEFAULT_VARIANT = "int8"

#: Sherpa-onnx generation knobs.
#: For Kokoro, ``sid`` is a speaker index into ``voices.bin`` (0..102,
#: 103 speakers in v1.1). For VITS (Melo), only sid=0 exists.
DEFAULT_SID = 0
DEFAULT_SILENCE_SCALE = 0.2

#: Maximum number of bytes to read from ffmpeg's stderr for an error
#: message. ffmpeg can be very chatty when misconfigured.
FFMPEG_STDERR_TAIL = 2000

#: Hard cap on the time we wait for the ffmpeg subprocess to finalise
#: the MP3 once all PCM has been written. 600 s (10 minutes) is
#: generous for a 2000-char input at 64 kbps; it exists only to
#: protect the worker from an ffmpeg that hangs (e.g. codec init
#: deadlock) without leaking a running subprocess. The request
#: budget itself is controlled by the reverse proxy, NOT here.
FFMPEG_TIMEOUT_S = 600.0

#: HTTP listen port for the long-running TTS service.
TTS_PORT = 8000
TTS_HOST = "0.0.0.0"

#: Queue + lane configuration.
#: 1 active inference at a time (the ``lane``) and up to QUEUE_MAX_WAITING
#: requests waiting for the lane. ``MAX_INFLIGHT = 1 + QUEUE_MAX_WAITING``
#: is the hard admission ceiling: a 10th concurrent request is rejected
#: with 429 IMMEDIATELY, without waiting, even if the worker is idle.
QUEUE_MAX_WAITING = 8
MAX_INFLIGHT = 1 + QUEUE_MAX_WAITING

#: Optional startup warmup. When ``WARMUP_ENABLED`` is truthy AND
#: ``WARMUP_TEXT`` is non-empty, the lifespan runs a short synthesis
#: BEFORE the HTTP server starts accepting requests, so the first
#: real client does not pay the model page-in + first-call overhead.
#: Default: OFF. Set ``WARMUP_ENABLED=1`` and ``WARMUP_TEXT`` to
#: a non-empty Chinese / mixed sentence to opt in.
WARMUP_ENABLED = False
WARMUP_TEXT = ""

#: Inter-segment silence in milliseconds. After every segment we
#: write this many ms of zero PCM to the same ffmpeg stdin so the
#: output does not have segments glued directly back-to-back.
INTER_SEGMENT_SILENCE_MS = 100

#: How long a temporary MP3 may sit on disk after the response has
#: been streamed before it is reaped. Generous enough to let slow
#: clients finish reading, short enough to avoid filling /tmp.
RESPONSE_TAIL_GRACE_S = 30.0

#: Stale-temp-file TTL (used at startup only). Files in the workdir
#: older than this are deleted on the next process start.
TEMP_FILE_TTL_S = 600

#: How long the BackgroundTask waits after the response has been fully
#: streamed before unlinking the temporary MP3. Generous enough to let
#: slow clients finish reading, short enough to avoid filling /tmp.
#: Currently unused; the BackgroundTask simply unlinks immediately
#: after the response is sent. Kept here for future use.
_legacy_tail_grace_unused = 30.0


# ---------------------------------------------------------------------------
# Env-var parsing helpers
# ---------------------------------------------------------------------------

def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_optional_int(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y", "t")


# ---------------------------------------------------------------------------
# Main config object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TtsConfig:
    """Immutable runtime configuration for the TTS service.

    Defaults match the spec; every field can be overridden via env var.
    """

    model_dir: Path = Path(
        os.environ.get("MODEL_DIR", "/models/kokoro-int8-multi-lang-v1_1")
    )
    #: ONNX precision to load: "fp32" or "int8". The container defaults
    #: to "int8" (smaller resident set, comfortably under the 1 GiB cap).
    variant: str = _env_str("VARIANT", DEFAULT_VARIANT)
    #: Number of CPU threads for sherpa-onnx (provider="cpu"). The spec
    #: fixes this at 2; the field exists so future tuning does not
    #: require a code change.
    threads: int = _env_int("THREADS", 2)
    #: Where the service writes per-request MP3 files. The default lives
    #: under /tmp; the BackgroundTask unlinks them after streaming.
    workdir: Path = Path(os.environ.get("TTS_WORKDIR", "/tmp/mytts-tts"))
    #: MP3 bitrate. Fixed at 64k and NOT exposed to the request body.
    bitrate: str = os.environ.get("BITRATE", MP3_BITRATE)
    #: ffmpeg subprocess finalisation timeout. Only the ffmpeg wait is
    #: bounded; the model generation itself is unbounded (clients control
    #: their own request budget via reverse-proxy timeouts).
    ffmpeg_timeout_s: float = _env_float("FFMPEG_TIMEOUT_S", FFMPEG_TIMEOUT_S)
    #: Stale-temp-file TTL (used at startup only).
    temp_file_ttl_s: int = _env_int("TEMP_FILE_TTL_S", TEMP_FILE_TTL_S)
    #: Speaker id. For Kokoro (v1.1) this indexes voices.bin (0..102,
    #: 103 speakers); for VITS (Melo) only sid=0 exists.
    sid: int = _env_int("TTS_SID", DEFAULT_SID)
    #: VITS silence_scale; passed via GenerationConfig. Kokoro ignores
    #: it (defensive swallow in the engine), so it is harmless there.
    silence_scale: float = _env_float("TTS_SILENCE_SCALE", DEFAULT_SILENCE_SCALE)
    #: Queue + lane capacity. ``max_inflight = 1 + max_waiting``.
    max_waiting: int = _env_int("QUEUE_MAX_WAITING", QUEUE_MAX_WAITING)
    #: Whether to run a short Chinese warmup before declaring ready.
    warmup_enabled: bool = _env_bool("WARMUP_ENABLED", WARMUP_ENABLED)
    #: Text used for the startup warmup.
    warmup_text: str = os.environ.get("WARMUP_TEXT", WARMUP_TEXT)
    #: Inter-segment silence in milliseconds.
    inter_segment_silence_ms: int = _env_int(
        "INTER_SEGMENT_SILENCE_MS", INTER_SEGMENT_SILENCE_MS,
    )

    @property
    def max_inflight(self) -> int:
        return 1 + int(self.max_waiting)

    def with_overrides(
        self,
        *,
        model_dir: Optional[Path] = None,
        variant: Optional[str] = None,
        threads: Optional[int] = None,
        workdir: Optional[Path] = None,
        bitrate: Optional[str] = None,
        ffmpeg_timeout_s: Optional[float] = None,
        temp_file_ttl_s: Optional[int] = None,
        sid: Optional[int] = None,
        silence_scale: Optional[float] = None,
        max_waiting: Optional[int] = None,
        warmup_enabled: Optional[bool] = None,
        warmup_text: Optional[str] = None,
        inter_segment_silence_ms: Optional[int] = None,
    ) -> "TtsConfig":
        """Return a new TtsConfig with the given fields overridden.

        Used by tests so they can build a config in-memory without
        mutating the env. Production code never calls this.
        """
        return TtsConfig(
            model_dir=Path(model_dir) if model_dir is not None else self.model_dir,
            variant=variant if variant is not None else self.variant,
            threads=threads if threads is not None else self.threads,
            workdir=Path(workdir) if workdir is not None else self.workdir,
            bitrate=bitrate if bitrate is not None else self.bitrate,
            ffmpeg_timeout_s=(
                ffmpeg_timeout_s
                if ffmpeg_timeout_s is not None
                else self.ffmpeg_timeout_s
            ),
            temp_file_ttl_s=(
                temp_file_ttl_s
                if temp_file_ttl_s is not None
                else self.temp_file_ttl_s
            ),
            sid=sid if sid is not None else self.sid,
            silence_scale=(
                silence_scale if silence_scale is not None else self.silence_scale
            ),
            max_waiting=(
                max_waiting if max_waiting is not None else self.max_waiting
            ),
            warmup_enabled=(
                warmup_enabled if warmup_enabled is not None else self.warmup_enabled
            ),
            warmup_text=warmup_text if warmup_text is not None else self.warmup_text,
            inter_segment_silence_ms=(
                inter_segment_silence_ms
                if inter_segment_silence_ms is not None
                else self.inter_segment_silence_ms
            ),
        )


def load_config() -> TtsConfig:
    """Build a :class:`TtsConfig` from the current process environment."""
    return TtsConfig()
