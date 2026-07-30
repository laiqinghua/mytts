#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/benchmark_model.py
==========================
Phase 0 benchmark for sherpa-onnx TTS backends (Kokoro multi-lang v1.1 and legacy VITS Melo zh_en), FP32 and INT8.

What this script does
---------------------
1. Loads the model exactly once at startup.
2. Runs `args.warmup` un-timed generations to warm caches / page-in memory.
   Warmup iterations encode an MP3 but immediately delete it (no permanent
   residue on disk).
3. Runs `args.iterations` timed generations:
     * The TTS produces a float32 mono PCM buffer (audio.samples).
     * The samples are piped to an ffmpeg subprocess via stdin; ffmpeg writes
       a uniquely-named MP3 file via libmp3lame. We do NOT use stdout
       capture or BytesIO for the encoded output.
4. Captures RSS memory before model load, after model load, and after the
   iteration loop, plus an OS-level peak RSS approximation.
5. Emits a single machine-readable JSON report under `--output-dir`.

Failure handling
----------------
* The model directory is validated up-front; missing required files exit
  with code 3, an LFS-pointer / truncated ONNX exits with code 3.
* The output directory is pre-flight checked for writability (catches the
  common "host reports/ is owned by root" mistake before we burn a model
  load on it). If unwritable, the script exits with code 6.
* Any ffmpeg error kills its in-flight partial MP3 and aborts the run with
  code 5.
* A failed iteration tries to write a partial report (`status="failed"`)
  for diagnostic purposes, but the partial-report write is itself
  wrapped in a try/except so a secondary I/O error can never mask the
  original iteration error.

This module is deliberately structured so its pure-logic helpers
(`validate_bitrate`, `build_ffmpeg_cmd`, `check_model_files`,
`is_git_lfs_pointer`, `samples_to_pcm_bytes`, `make_output_path`,
`get_peak_rss_bytes`, `_ensure_writable`, `parse_positive_int`,
`parse_non_negative_int`, `parse_positive_float`) can be unit-tested
without loading the actual TTS model.

Memory measurement caveat
-------------------------
``get_peak_rss_bytes`` uses ``resource.getrusage(RUSAGE_SELF)`` which only
covers the Python process itself; it does NOT cover subprocesses
(ffmpeg) nor the container / cgroup as a whole. For full container-level
evidence on the remote host, query ``docker stats`` (or read the cgroup
peak memory counter under
``/sys/fs/cgroup/system.slice/docker-<id>.scope/memory.peak``) at the
end of the run; see README §5.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

# Heavy / native imports are deferred to the functions that need them so
# that `import benchmark_model` succeeds in a minimal test environment
# (e.g. a local pytest run that exercises only the pure-logic helpers
# before the model is downloaded).
#
#   * ``sherpa_onnx``  -- pulled in inside ``load_tts``
#   * ``psutil``       -- pulled in inside ``get_rss_bytes``


# ---------------------------------------------------------------------------
# Static configuration: the file sets sherpa-onnx TTS backends need.
# ---------------------------------------------------------------------------
# VITS (Melo zh_en) auxiliary files.
REQUIRED_FILES_VITS_COMMON: List[str] = [
    "tokens.txt",
    "lexicon.txt",
    "phone.fst",
    "date.fst",
    "number.fst",
    "new_heteronym.fst",
    "dict",
]
# Kokoro multi-lang (v1.1) auxiliary files. The presence of ``voices.bin``
# is what distinguishes a Kokoro directory from a VITS one at runtime.
REQUIRED_FILES_KOKORO_COMMON: List[str] = [
    "tokens.txt",
    "voices.bin",
    "espeak-ng-data",
    "dict",
    "lexicon-zh.txt",
    "lexicon-us-en.txt",
    "phone-zh.fst",
    "date-zh.fst",
    "number-zh.fst",
]
REQUIRED_FILES_FP32: List[str] = ["model.onnx"] + REQUIRED_FILES_VITS_COMMON
REQUIRED_FILES_INT8: List[str] = ["model.int8.onnx"] + REQUIRED_FILES_VITS_COMMON

# Allowed MP3 bitrate strings. libmp3lame accepts a wide range; we cap at
# the LAME sane maximum and standard radio/CD tiers.
VALID_BITRATES = {
    "16k", "24k", "32k", "40k", "48k", "64k",
    "80k", "96k", "112k", "128k", "160k", "192k",
    "224k", "256k", "320k",
}

# GenerationConfig defaults. For Kokoro v1.1 ``sid`` indexes
# ``voices.bin`` (0..102, 103 speakers); for VITS (Melo zh_en) only sid=0
# exists. speed 1.0 is neutral.
DEFAULT_SID = 0
DEFAULT_SPEED = 1.0
# silence_scale is VITS-specific: 0.0 means "no extra silence between
# sentences" and is the neutral choice for an arbitrary concatenation of
# text spans. We set it explicitly so behaviour is stable across sherpa-onnx
# versions that may pick a different default.
DEFAULT_SILENCE_SCALE = 0.2

# Hard caps for input parameter validation. Threads beyond this almost
# certainly indicate a typo (or someone trying to do CPU oversubscription).
MAX_THREADS = 256

# Minimum reasonable file sizes for the real ONNX checkpoints, used to
# reject LFS pointers and truncated downloads. For Kokoro int8 v1.1 the
# real model.int8.onnx is ~89 MiB; for Melo FP32 ~163 MiB. These
# thresholds are well below those numbers but orders of magnitude above a
# ~133-byte LFS pointer stub.
MIN_MODEL_SIZES: Dict[str, int] = {
    "fp32": 20 * 1024 * 1024,   # 20 MiB
    "int8": 10 * 1024 * 1024,   # 10 MiB
}
# Anything smaller than this is treated as a stub (LFS pointer or
# truncated download), not a real model file.
LFS_POINTER_MAX_SIZE: int = 4096


class InvalidModelFileError(Exception):
    """Raised when a model file is present but is not a valid ONNX checkpoint.

    Distinct from ``FileNotFoundError`` so the CLI can map it to a
    specific error category ("the file is the wrong kind of file")
    rather than just "the file is missing".
    """
    pass


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable, no sherpa-onnx import).
# ---------------------------------------------------------------------------
def parse_positive_int(value: Any, *, name: str, max_allowed: int = MAX_THREADS) -> int:
    """argparse type: accept a string, return an int >= 1 and <= max_allowed."""
    if isinstance(value, float) and not value.is_integer():
        raise argparse.ArgumentTypeError(
            f"--{name} must be an integer, got {value!r}"
        )
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"--{name} must be an integer, got {value!r}"
        ) from None
    if n < 1:
        raise argparse.ArgumentTypeError(
            f"--{name} must be >= 1, got {n}"
        )
    if n > max_allowed:
        raise argparse.ArgumentTypeError(
            f"--{name} must be <= {max_allowed}, got {n}"
        )
    return n


def parse_non_negative_int(value: Any, *, name: str, max_allowed: int = 10_000) -> int:
    """argparse type: accept a string, return an int >= 0 and <= max_allowed."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"--{name} must be an integer, got {value!r}"
        ) from None
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"--{name} must be >= 0, got {n}"
        )
    if n > max_allowed:
        raise argparse.ArgumentTypeError(
            f"--{name} must be <= {max_allowed}, got {n}"
        )
    return n


def parse_positive_float(value: Any, *, name: str, max_allowed: float = 10.0) -> float:
    """argparse type: accept a string, return a float > 0 and <= max_allowed."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"--{name} must be a number, got {value!r}"
        ) from None
    if f <= 0:
        raise argparse.ArgumentTypeError(
            f"--{name} must be > 0, got {f}"
        )
    if f > max_allowed:
        raise argparse.ArgumentTypeError(
            f"--{name} must be <= {max_allowed}, got {f}"
        )
    return f


def validate_bitrate(bitrate: str) -> str:
    """Validate that ``bitrate`` is a libmp3lame-compatible string.

    Returns the bitrate unchanged on success. Raises ``SystemExit`` (via
    ``argparse``) on failure so the CLI rejects bad input immediately.
    """
    if bitrate not in VALID_BITRATES:
        raise argparse.ArgumentTypeError(
            f"invalid --bitrate {bitrate!r}; allowed: {sorted(VALID_BITRATES)}"
        )
    return bitrate


def _resolve_onnx_path(model_dir: Path, variant: str) -> Optional[Path]:
    """Pick the ONNX file to load.

    The INT8 package ships ``model.int8.onnx``; the FP32 package ships
    ``model.onnx``. Some distributions name the quantised model
    ``model.onnx`` directly. We prefer ``model.int8.onnx`` when
    ``variant=="int8"``, then fall back to whichever exists. The
    LFS-pointer / size sanity check happens afterwards in
    :func:`check_model_files`.
    """
    int8 = model_dir / "model.int8.onnx"
    fp32 = model_dir / "model.onnx"
    if variant == "int8" and int8.exists():
        return int8
    if fp32.exists():
        return fp32
    if int8.exists():
        return int8
    return None


def check_model_files(
    model_dir: Path, variant: str, model_type: str = "auto",
) -> Path:
    """Validate that the model directory has every file the backend needs
    AND that the ONNX itself is a real model (not an LFS pointer or a
    truncated download).

    ``model_type`` is one of ``"auto"``, ``"kokoro"``, ``"vits"``. When
    ``"auto"`` (the default) it is inferred from the directory: a
    ``voices.bin`` file marks a Kokoro directory, otherwise VITS.

    Returns the absolute path to the chosen ONNX model. Raises:
      * ``FileNotFoundError`` if any required file is missing, or
      * ``InvalidModelFileError`` if the ONNX is present but is an
        LFS pointer stub or is too small to be a real model.
    """
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"model directory does not exist: {model_dir}. "
            f"Run scripts/download_model.sh first."
        )
    if model_type == "auto":
        model_type = "kokoro" if (model_dir / "voices.bin").exists() else "vits"
    if model_type == "kokoro":
        common = REQUIRED_FILES_KOKORO_COMMON
    else:
        common = REQUIRED_FILES_VITS_COMMON
    missing = [f for f in common if not (model_dir / f).exists()]

    onnx_path = _resolve_onnx_path(model_dir, variant)
    if onnx_path is None:
        missing.append("model.int8.onnx" if variant == "int8" else "model.onnx")

    if missing:
        raise FileNotFoundError(
            f"missing required files for model_type={model_type} "
            f"variant={variant} under {model_dir}: {missing}"
        )

    # ---- ONNX sanity: not an LFS pointer, not truncated ----------------
    if is_git_lfs_pointer(onnx_path):
        raise InvalidModelFileError(
            f"{onnx_path.name} under {model_dir} is a Git LFS pointer "
            f"(a small text stub), not a real ONNX model. "
            f"Re-run scripts/download_model.sh to fetch a complete model."
        )
    actual_size = onnx_path.stat().st_size
    min_size = MIN_MODEL_SIZES[variant]
    if actual_size < min_size:
        raise InvalidModelFileError(
            f"{onnx_path.name} under {model_dir} is {actual_size} bytes, "
            f"which is below the minimum reasonable size for {variant} "
            f"({min_size} bytes). The file is likely truncated or "
            f"corrupted. Re-run scripts/download_model.sh."
        )

    return onnx_path


def is_git_lfs_pointer(path: Path) -> bool:
    """Return True if ``path`` looks like a Git LFS pointer stub.

    A genuine Git LFS pointer is a small text file whose first line is
    ``version https://git-lfs.github.com/spec/v1`` followed by an
    ``oid sha256:...`` and ``size <N>`` line. Total length is typically
    100-200 bytes; the real ONNX is 50+ MiB. We size-then-text-sniff
    so we do not pay a read syscall on a multi-gigabyte real model.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size > LFS_POINTER_MAX_SIZE:
        return False
    try:
        with path.open("rb") as f:
            head = f.read(512).decode("utf-8", errors="replace")
    except OSError:
        return False
    return "git-lfs.github.com/spec" in head


def samples_to_pcm_bytes(audio_samples) -> bytes:
    """Canonicalize sherpa-onnx ``audio.samples`` to little-endian
    float32 PCM bytes.

    sherpa-onnx 1.13.4 returns ``audio.samples`` as a Python list of
    Python floats, NOT a numpy ndarray. Calling ``.tobytes()`` on a
    Python list raises ``AttributeError``. We canonicalize to
    little-endian float32 (``<f4``) so the ffmpeg ``-f f32le`` decoder
    sees the same byte layout regardless of host endianness, and
    ``.tobytes()`` gives a buffer the decoder can read directly.

    numpy is imported lazily so this module can be loaded in a minimal
    test environment that has sherpa_onnx but not numpy.
    """
    import numpy as np  # lazy: only needed for the array conversion
    arr = np.asarray(audio_samples, dtype=np.dtype("<f4"))
    return arr.tobytes()


def build_ffmpeg_cmd(sample_rate: int, bitrate: str, output_path: Path) -> List[str]:
    """Build the ffmpeg command to encode f32le mono PCM -> MP3 file.

    PCM comes in via stdin (``pipe:0``). The MP3 is written to a real file
    so we can measure its size; we never read ffmpeg's stdout.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",                       # overwrite if a name ever collides
        "-f", "f32le",              # float32 little-endian
        "-ar", str(sample_rate),    # input sample rate
        "-ac", "1",                 # mono
        "-i", "pipe:0",             # PCM from stdin
        "-codec:a", "libmp3lame",   # MP3 encoder
        "-b:a", bitrate,            # target bitrate
        "-f", "mp3",
        str(output_path),
    ]


def make_output_path(output_dir: Path, variant: str, iter_idx: int) -> Path:
    """Generate a unique MP3 output path.

    Uniqueness is achieved via millisecond-resolution timestamp + 8 hex
    characters of UUID4. This is enough to avoid collisions even when
    several reports are written back-to-back in the same directory.
    """
    ts_ms = int(time.time() * 1000)
    short = uuid.uuid4().hex[:8]
    return output_dir / f"{variant}_iter{iter_idx:03d}_{ts_ms}_{short}.mp3"


def get_rss_bytes() -> int:
    """Current resident set size in bytes for this process."""
    import psutil  # lazy: native extension import
    return psutil.Process(os.getpid()).memory_info().rss


def get_peak_rss_bytes() -> int:
    """OS-reported peak RSS in bytes.

    On Linux, ``getrusage(RUSAGE_SELF).ru_maxrss`` is in *kilobytes*; on
    macOS it is in *bytes*. We normalize so the JSON value is always bytes.
    """
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(val)
    return int(val) * 1024


def _ensure_writable(output_dir: Path) -> bool:
    """Verify the output directory is writable by the current process.

    This pre-check catches the common "host-side reports/ directory is
    owned by root" failure mode BEFORE we spend ~30s loading the model,
    so the operator gets a clear, actionable error immediately.

    Returns True if a probe file can be written and removed; False
    otherwise (caller should abort with exit code 6).
    """
    probe = output_dir / f".write_probe_{os.getpid()}_{int(time.time() * 1000)}"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError as e:
        # Best-effort cleanup; ignore secondary failures.
        try:
            if probe.exists():
                probe.unlink()
        except OSError:
            pass
        print(
            f"[benchmark] output dir is not writable: {output_dir} ({e})",
            file=sys.stderr,
        )
        try:
            user_info = f"uid={os.getuid()} gid={os.getgid()}"
        except AttributeError:
            # Non-POSIX (Windows): uid/gid are not available.
            user_info = "(uid/gid unavailable)"
        print(f"[benchmark] current user: {user_info}", file=sys.stderr)
        print(
            f"[benchmark] fix on the host: 'sudo chown -R $(id -u):$(id -g) "
            f"{output_dir}/' (or use HOST_UID/HOST_GID in docker compose).",
            file=sys.stderr,
        )
        return False


# ---------------------------------------------------------------------------
# Model load + generation. sherpa_onnx is imported lazily.
# ---------------------------------------------------------------------------
def load_tts(model_dir: Path, variant: str, threads: int):
    """Build and return a ``sherpa_onnx.OfflineTts``.

    The backend is auto-detected from ``model_dir``:
      * ``kokoro`` -- a ``voices.bin`` file is present. Builds an
        ``OfflineTtsKokoroModelConfig`` (model / voices / tokens /
        data_dir / dict_dir / lexicon-zh + lexicon-us-en) plus the
        ``phone-zh/date-zh/number-zh`` rule FSTs. 103 speakers;
        ``sid`` indexes ``voices.bin`` (0..102).
      * ``vits``   -- legacy ``vits-melo-tts-zh_en`` (no ``voices.bin``).
        Builds an ``OfflineTtsVitsModelConfig`` plus the
        ``phone/date/number`` rule FSTs. Single speaker (sid=0).

    Both branches use provider="cpu", num_threads=user-configured,
    max_num_sentences=1 and call ``config.validate()`` explicitly so
    misconfiguration produces a clear error here instead of a confusing
    crash from the C++ runtime later.
    """
    import sherpa_onnx  # lazy: heavy native import

    onnx_path = check_model_files(model_dir, variant)
    model_type = "kokoro" if (model_dir / "voices.bin").exists() else "vits"

    if model_type == "kokoro":
        kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig()
        kokoro_cfg.model = onnx_path.as_posix()
        kokoro_cfg.voices = (model_dir / "voices.bin").as_posix()
        kokoro_cfg.tokens = (model_dir / "tokens.txt").as_posix()
        kokoro_cfg.data_dir = (model_dir / "espeak-ng-data").as_posix()
        kokoro_cfg.dict_dir = (model_dir / "dict").as_posix()
        # Kokoro uses the Chinese + US-English lexicons.
        kokoro_cfg.lexicon = ",".join([
            (model_dir / "lexicon-zh.txt").as_posix(),
            (model_dir / "lexicon-us-en.txt").as_posix(),
        ])

        model_cfg = sherpa_onnx.OfflineTtsModelConfig()
        model_cfg.provider = "cpu"
        model_cfg.num_threads = int(threads)
        model_cfg.debug = False
        model_cfg.kokoro = kokoro_cfg

        cfg = sherpa_onnx.OfflineTtsConfig()
        cfg.model = model_cfg
        cfg.rule_fsts = ",".join([
            (model_dir / "phone-zh.fst").as_posix(),
            (model_dir / "date-zh.fst").as_posix(),
            (model_dir / "number-zh.fst").as_posix(),
        ])
        cfg.max_num_sentences = 1
    else:
        vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig()
        vits_cfg.model = onnx_path.as_posix()
        vits_cfg.lexicon = (model_dir / "lexicon.txt").as_posix()
        vits_cfg.tokens = (model_dir / "tokens.txt").as_posix()
        # Intentionally NOT setting vits_cfg.data_dir: sherpa-onnx >=
        # 1.12.15 locates the dict/ subdirectory via lexicon/tokens.

        model_cfg = sherpa_onnx.OfflineTtsModelConfig()
        model_cfg.provider = "cpu"
        model_cfg.num_threads = int(threads)
        model_cfg.debug = False
        model_cfg.vits = vits_cfg

        cfg = sherpa_onnx.OfflineTtsConfig()
        cfg.model = model_cfg
        cfg.rule_fsts = ",".join([
            (model_dir / "phone.fst").as_posix(),
            (model_dir / "date.fst").as_posix(),
            (model_dir / "number.fst").as_posix(),
        ])
        cfg.max_num_sentences = 1

    # Explicit validation. The sherpa-onnx binding returns True for a valid
    # configuration and False otherwise.
    try:
        is_valid = bool(cfg.validate())
    except Exception as e:  # noqa: BLE001 -- surface any native-side error
        raise RuntimeError(
            f"sherpa_onnx.OfflineTtsConfig.validate() raised: {e}"
        ) from e
    if not is_valid:
        raise RuntimeError(
            "sherpa_onnx.OfflineTtsConfig.validate() failed:\n"
            f"  model_dir:  {model_dir}\n"
            f"  variant:    {variant}\n"
            f"  model_type: {model_type}\n"
            f"  onnx:       {onnx_path}"
        )

    return sherpa_onnx.OfflineTts(cfg)


def _run_ffmpeg(cmd: List[str], pcm_bytes: bytes, timeout_s: int = 120) -> None:
    """Pipe PCM into ffmpeg; raise on failure (after cleaning partial MP3)."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,   # never capture ffmpeg's stdout
        stderr=subprocess.PIPE,
    )
    try:
        _, stderr = proc.communicate(input=pcm_bytes, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RuntimeError(f"ffmpeg timed out after {timeout_s}s")
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (rc={proc.returncode}): "
            f"{stderr.decode(errors='replace')[:1000]}"
        )


def _make_generation_config(sherpa_onnx, sid: int, speed: float,
                            silence_scale: float):
    """Build a sherpa_onnx.GenerationConfig with the right knobs.

    The official binding exposes ``OfflineTts.generate(text, config)`` where
    ``config`` is a ``GenerationConfig`` carrying ``sid`` / ``speed`` /
    ``silence_scale``. Older kwargs-only forms are deprecated and may be
    removed in newer releases; using the object form keeps us forward-safe.
    """
    gen_config = sherpa_onnx.GenerationConfig()
    gen_config.sid = int(sid)
    gen_config.speed = float(speed)
    # silence_scale only exists on VITS-style backends; setting it on
    # backends that ignore it is harmless. Bound conservatively to avoid
    # pathological gap insertion between segments.
    try:
        gen_config.silence_scale = float(silence_scale)
    except AttributeError:
        # Future-proofing: very new sherpa-onnx may rename/move this.
        pass
    return gen_config


def generate_one(
    tts,
    text: str,
    sid: int,
    speed: float,
    sample_rate: int,
    bitrate: str,
    output_dir: Path,
    variant: str,
    iter_idx: int,
    *,
    keep_mp3: bool = True,
    silence_scale: float = DEFAULT_SILENCE_SCALE,
) -> Dict[str, Any]:
    """Run a single TTS generation + MP3 encode. Return metrics dict.

    The reported ``generation_time_s`` covers the TTS call only; the
    additional ``encode_time_s`` covers the ffmpeg invocation so the
    caller can see the encoding overhead separately. ``rtf`` is computed
    using the TTS-only time, per the spec.

    ``keep_mp3`` controls whether the encoded MP3 stays on disk:
      * True (default for timed iterations): the MP3 is kept so the report
        can reference it and operators can listen to it.
      * False (used by warmup): the MP3 is deleted as soon as its size has
        been recorded, so /reports never accumulates warmup artefacts.
    """
    import sherpa_onnx  # lazy: heavy native import

    output_path = make_output_path(output_dir, variant, iter_idx)
    ffmpeg_cmd = build_ffmpeg_cmd(sample_rate, bitrate, output_path)

    # ---- TTS generation --------------------------------------------------
    gen_config = _make_generation_config(
        sherpa_onnx, sid=sid, speed=speed, silence_scale=silence_scale,
    )
    t0 = time.perf_counter()
    audio = tts.generate(text, gen_config)
    tts_time = time.perf_counter() - t0

    # The sherpa-onnx 1.13.4 Python binding hands back ``audio.samples`` as
    # a Python list of Python floats, not a numpy ndarray. Calling
    # ``.tobytes()`` on a list raises ``AttributeError``; route through
    # ``samples_to_pcm_bytes`` which canonicalises to little-endian
    # float32 (``<f4``) so the ffmpeg ``-f f32le`` decoder sees the
    # expected byte layout on any host.
    samples = audio.samples
    pcm_bytes = samples_to_pcm_bytes(samples)

    # ---- MP3 encoding via ffmpeg subprocess ------------------------------
    t1 = time.perf_counter()
    try:
        _run_ffmpeg(ffmpeg_cmd, pcm_bytes)
    except Exception:
        # Clean up any half-written MP3 so the output dir is tidy on failure.
        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                pass
        raise
    encode_time = time.perf_counter() - t1

    audio_duration = float(len(samples)) / float(sample_rate)
    rtf = (tts_time / audio_duration) if audio_duration > 0 else float("inf")
    mp3_size = output_path.stat().st_size

    # Warmup iterations do not leave artefacts on disk. We still record
    # the size so a future change that flips the flag can rely on a real
    # measurement rather than 0.
    if not keep_mp3:
        try:
            output_path.unlink()
        except OSError:
            pass
        mp3_path_recorded: Optional[str] = None
    else:
        mp3_path_recorded = str(output_path)

    return {
        "idx": int(iter_idx),
        "generation_time_s": float(tts_time),
        "encode_time_s": float(encode_time),
        "audio_samples": int(len(samples)),
        "audio_duration_s": float(audio_duration),
        "rtf": float(rtf),
        "mp3_path": mp3_path_recorded,
        "mp3_size_bytes": int(mp3_size),
        "rss_after_bytes": int(get_rss_bytes()),
        "kept_mp3": bool(keep_mp3),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark_model.py",
        description="Phase 0 benchmark for sherpa-onnx TTS (Kokoro multi-lang v1.1 / VITS Melo zh_en).",
    )
    p.add_argument(
        "--model-dir", type=Path,
        default=Path(os.environ.get("MODEL_DIR", "/models/kokoro-int8-multi-lang-v1_1")),
        help="Directory containing the extracted model files.",
    )
    p.add_argument(
        "--variant", choices=["fp32", "int8"], default="fp32",
        help="Which ONNX to benchmark.",
    )
    p.add_argument(
        "--threads",
        type=lambda v: parse_positive_int(v, name="threads"),
        default=parse_positive_int(
            os.environ.get("THREADS", "2"), name="threads",
        ),
        help="Number of CPU threads for sherpa-onnx (>=1, default 2).",
    )
    p.add_argument(
        "--iterations",
        type=lambda v: parse_positive_int(v, name="iterations"),
        default=parse_positive_int(
            os.environ.get("ITERATIONS", "5"), name="iterations",
        ),
        help="Number of timed iterations (>=1, default 5).",
    )
    p.add_argument(
        "--warmup",
        type=lambda v: parse_non_negative_int(v, name="warmup"),
        default=parse_non_negative_int(
            os.environ.get("WARMUP", "1"), name="warmup",
        ),
        help="Number of un-timed warmup iterations (>=0, default 1).",
    )
    text_group = p.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", type=str, help="Input text (UTF-8).")
    text_group.add_argument(
        "--text-file", type=Path,
        help="Path to a UTF-8 text file; the file's first line-stripped contents are used.",
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=Path(os.environ.get("REPORTS_DIR", "/reports")),
        help="Directory for the JSON report and per-iteration MP3 files.",
    )
    p.add_argument(
        "--bitrate", type=validate_bitrate, default=os.environ.get("BITRATE", "64k"),
        help="MP3 bitrate, e.g. 64k, 128k, 192k.",
    )
    p.add_argument(
        "--sid", type=int, default=DEFAULT_SID,
        help="Speaker id; Kokoro indexes voices.bin (0..102), VITS only 0 (default 0).",
    )
    p.add_argument(
        "--speed",
        type=lambda v: parse_positive_float(v, name="speed"),
        default=parse_positive_float(
            os.environ.get("SPEED", str(DEFAULT_SPEED)), name="speed",
        ),
        help="Speech speed scalar (default 1.0, must be > 0).",
    )
    p.add_argument(
        "--silence-scale",
        type=lambda v: parse_positive_float(v, name="silence-scale"),
        default=parse_positive_float(
            os.environ.get("SILENCE_SCALE", str(DEFAULT_SILENCE_SCALE)),
            name="silence-scale",
        ),
        help="VITS silence_scale via GenerationConfig (Kokoro ignores it; default 0.2).",
    )
    p.add_argument(
        "--keep-warmup-mp3",
        action="store_true",
        help="Keep the MP3 files generated during warmup (default: discard).",
    )
    p.add_argument(
        "--report-name", type=str, default=None,
        help="Override the JSON report filename (default: auto).",
    )
    return p


def _read_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    try:
        return args.text_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError as e:
        raise SystemExit(f"--text-file not found: {args.text_file}") from e


def _compute_summary(iterations: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not iterations:
        return {
            "iterations": 0,
            "median_generation_time_s": None,
            "min_generation_time_s": None,
            "max_generation_time_s": None,
            "mean_rtf": None,
            "median_rtf": None,
            "min_rtf": None,
            "max_rtf": None,
            "median_audio_duration_s": None,
            "total_mp3_bytes": 0,
        }
    gen_times = [it["generation_time_s"] for it in iterations]
    rtfs = [it["rtf"] for it in iterations]
    durations = [it["audio_duration_s"] for it in iterations]
    mp3_sizes = [it["mp3_size_bytes"] for it in iterations]
    return {
        "iterations": len(iterations),
        "median_generation_time_s": statistics.median(gen_times),
        "min_generation_time_s": min(gen_times),
        "max_generation_time_s": max(gen_times),
        "mean_rtf": statistics.mean(rtfs),
        "median_rtf": statistics.median(rtfs),
        "min_rtf": min(rtfs),
        "max_rtf": max(rtfs),
        "median_audio_duration_s": statistics.median(durations),
        "total_mp3_bytes": int(sum(mp3_sizes)),
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    text = _read_text(args)
    if not text:
        print("[benchmark] empty text, nothing to do", file=sys.stderr)
        return 2

    output_dir: Path = args.output_dir
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(
            f"[benchmark] cannot create output dir {output_dir}: {e}",
            file=sys.stderr,
        )
        return 6
    # Pre-flight writability check: catches the common "host reports/
    # is owned by root" failure BEFORE we burn a model load on it.
    if not _ensure_writable(output_dir):
        return 6

    # ---- Pre-flight: validate model files -------------------------------
    try:
        onnx_path = check_model_files(args.model_dir, args.variant)
    except (FileNotFoundError, InvalidModelFileError) as e:
        print(f"[benchmark] {e}", file=sys.stderr)
        return 3

    # ---- Load model (timed) --------------------------------------------
    rss_before_load = get_rss_bytes()
    t_load = time.perf_counter()
    try:
        tts = load_tts(args.model_dir, args.variant, args.threads)
    except Exception as e:  # noqa: BLE001
        print(f"[benchmark] failed to load model: {e}", file=sys.stderr)
        return 4
    load_time = time.perf_counter() - t_load
    rss_after_load = get_rss_bytes()
    sample_rate = int(tts.sample_rate)
    print(
        f"[benchmark] loaded variant={args.variant} threads={args.threads} "
        f"sample_rate={sample_rate} load_time={load_time:.3f}s "
        f"rss_after_load={rss_after_load/1024/1024:.1f}MiB",
        file=sys.stderr,
    )

    # ---- Warmup ---------------------------------------------------------
    for w in range(args.warmup):
        try:
            generate_one(
                tts, text, args.sid, args.speed, sample_rate,
                args.bitrate, output_dir, args.variant, iter_idx=-(w + 1),
                keep_mp3=bool(args.keep_warmup_mp3),
                silence_scale=float(args.silence_scale),
            )
        except Exception as e:  # noqa: BLE001
            print(f"[benchmark] warmup {w} failed: {e}", file=sys.stderr)
            # Warmup failures are non-fatal but logged.

    # ---- Timed iterations ----------------------------------------------
    iterations: List[Dict[str, Any]] = []
    rss_before_runs = get_rss_bytes()
    try:
        for i in range(args.iterations):
            r = generate_one(
                tts, text, args.sid, args.speed, sample_rate,
                args.bitrate, output_dir, args.variant, iter_idx=i,
                keep_mp3=True,
                silence_scale=float(args.silence_scale),
            )
            iterations.append(r)
            print(
                f"[benchmark] iter={i} tts={r['generation_time_s']:.3f}s "
                f"enc={r['encode_time_s']:.3f}s "
                f"audio={r['audio_duration_s']:.2f}s "
                f"rtf={r['rtf']:.3f} "
                f"mp3={r['mp3_size_bytes']}B",
                file=sys.stderr,
            )
    except Exception as e:  # noqa: BLE001
        print(f"[benchmark] iteration failed: {e}", file=sys.stderr)
        # Persist a partial report so the operator has diagnostic data.
        # The pre-flight writability check above catches the common
        # "reports/ is not writable" case, but if it still fails here
        # we MUST NOT let the report-write traceback mask the original
        # iteration error -- that is the error the operator needs to see.
        try:
            _write_report(args, output_dir, onnx_path, sample_rate, load_time,
                          rss_before_load, rss_after_load, rss_before_runs,
                          get_rss_bytes(), iterations, status="failed",
                          error=str(e))
        except Exception as report_err:  # noqa: BLE001
            print(
                f"[benchmark] WARNING: could not write partial report: "
                f"{report_err}",
                file=sys.stderr,
            )
        return 5
    rss_after_runs = get_rss_bytes()

    # ---- Persist JSON report -------------------------------------------
    _write_report(args, output_dir, onnx_path, sample_rate, load_time,
                  rss_before_load, rss_after_load, rss_before_runs,
                  rss_after_runs, iterations, status="ok")
    return 0


def _write_report(
    args: argparse.Namespace,
    output_dir: Path,
    onnx_path: Path,
    sample_rate: int,
    load_time: float,
    rss_before_load: int,
    rss_after_load: int,
    rss_before_runs: int,
    rss_after_runs: int,
    iterations: List[Dict[str, Any]],
    status: str,
    error: Optional[str] = None,
) -> Path:
    summary = _compute_summary(iterations)
    report: Dict[str, Any] = {
        "schema_version": 2,
        "status": status,
        "error": error,
        "config": {
            "model_dir": str(args.model_dir.resolve()),
            "variant": args.variant,
            "threads": int(args.threads),
            "iterations": int(args.iterations),
            "warmup": int(args.warmup),
            "text": args.text if args.text is not None else None,
            "text_file": str(args.text_file.resolve()) if args.text_file is not None else None,
            "text_chars": len(args.text) if args.text is not None else None,
            "bitrate": args.bitrate,
            "sid": int(args.sid),
            "speed": float(args.speed),
            "silence_scale": float(args.silence_scale),
            "keep_warmup_mp3": bool(args.keep_warmup_mp3),
        },
        "model": {
            "onnx_path": str(onnx_path),
            "sample_rate": sample_rate,
            "load_time_s": float(load_time),
        },
        "memory": {
            "rss_before_load_bytes": int(rss_before_load),
            "rss_after_load_bytes": int(rss_after_load),
            "rss_before_runs_bytes": int(rss_before_runs),
            "rss_after_runs_bytes": int(rss_after_runs),
            "rss_peak_bytes": int(get_peak_rss_bytes()),
            "scope": "python_process_only",
            "scope_note": (
                "rss_*_bytes and rss_peak_bytes come from "
                "psutil.Process.memory_info().rss and "
                "resource.getrusage(RUSAGE_SELF).ru_maxrss. They cover ONLY "
                "this Python process. They DO NOT include ffmpeg subprocess "
                "memory, nor the container / cgroup as a whole. For "
                "container-level evidence, query `docker stats <cid>` or "
                "read cgroup peak memory on the remote host during/after "
                "the run; the Phase 0 acceptance threshold <1 GiB should "
                "be cross-checked against that container-wide number."
            ),
        },
        "iterations": iterations,
        "summary": summary,
    }
    if args.report_name:
        report_name = args.report_name
    else:
        ts = int(time.time())
        report_name = f"benchmark_{args.variant}_t{args.threads}_{ts}.json"
    report_path = output_dir / report_name
    # Atomic write: write to a temp file, then rename.
    tmp_path = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(report_path)
    print(f"[benchmark] report saved: {report_path}", file=sys.stderr)
    return report_path


if __name__ == "__main__":
    sys.exit(main())
