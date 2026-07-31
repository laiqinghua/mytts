"""
app/service.py
==============
Single-lane inference + ffmpeg glue for the Phase 1 TTS service.

Public surface
--------------
* :class:`QueueFullError` -- raised IMMEDIATELY (no waiting) when the
  combined active + waiting count would exceed ``config.max_inflight``.
  Mapped to HTTP 429 by the route handler.
* :class:`InferenceError` -- raised when the engine, ffmpeg pipeline,
  or the per-request worker fails for any other reason. Mapped to
  HTTP 500.
* :class:`TtsService`     -- the service object the API calls into.

Concurrency model (the part that matters)
----------------------------------------
The service is *single-lane* and *back-pressured*. At any moment:

  active  in {0, 1}            -- exactly one inference in flight
  waiting in [0, max_waiting]   -- FIFO queue of requests awaiting the
                                    lane
  max_inflight = 1 + max_waiting
  Total requests past admission >= max_inflight -> QueueFullError
  (rejected immediately, with no wait).

A request goes through three states:

  1. ADMIT (under ``_state_lock``):
        atomic check ``active + waiting < max_inflight``,
        ``waiting += 1``.
  2. ACQUIRE LANE (FIFO via ``asyncio.Lock``):
        awaits ``_lane.acquire()``.
  3. RUN (no async timeout):
        awaits ``asyncio.to_thread(sync_generate, ...)`` with NO
        surrounding ``wait_for``. The native sherpa_onnx call cannot
        be cancelled, and the lane is held until the worker truly
        finishes -- even if the HTTP request is cancelled by the
        client. Cancellation of the awaiting coroutine simply
        *detaches* from the still-running worker; the worker keeps
        the lane busy and releases it only on completion.

The lane is an ``asyncio.Lock`` (1-permit) so waiters are served in
FIFO order. The single ``_state_lock`` is only held across the
counter increments/decrements and the admission check, never across
the worker.

File lifecycle
--------------
For each request the worker:
  1. Allocates a unique ``workdir/<uuid>.tmp.mp3`` path.
  2. Spawns **one** ffmpeg subprocess that consumes concatenated
     float32-le mono PCM on stdin (one segment + inter-segment zero
     silence after another) and writes the encoded MP3 to the temp path.
  3. On success: atomic ``os.replace(tmp, final)`` and returns
     ``workdir/<uuid>.mp3``.
  4. On any failure (engine error, ffmpeg error, encode failure):
     the temp file is unlinked before re-raising.

BytesIO is explicitly NOT used; ffmpeg is the only consumer of the
PCM stream, and it gets it via stdin.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional, Set

import numpy as np

from app.config import FFMPEG_STDERR_TAIL, TtsConfig
from app.engine import TtsEngine


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class QueueFullError(RuntimeError):
    """Raised when admitting a new request would exceed ``max_inflight``.

    The request never waits: this is pure back-pressure, not a
    queue-wait timeout. Maps to HTTP 429.
    """


class InferenceError(RuntimeError):
    """Raised when the engine or ffmpeg pipeline failed.

    Maps to HTTP 500. The error string is user-safe: it does not
    include the model path or any internal detail beyond a short
    hint about the failure category.
    """


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_ffmpeg_cmd(
    sample_rate: int,
    bitrate: str,
    output_path: Path,
    channels: int = 1,
) -> List[str]:
    """Build the ffmpeg command for ``f32le`` mono PCM -> MP3 file.

    The output is a real file on disk; ffmpeg's stdout is dropped.
    This mirrors the Phase 0 benchmark's encoder so behaviour is
    identical between the benchmark and the service.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if channels != 1:
        raise ValueError(f"only mono is supported, got channels={channels}")
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",                       # overwrite if a name ever collides
        "-f", "f32le",              # float32 little-endian
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-i", "pipe:0",
        "-codec:a", "libmp3lame",
        "-b:a", bitrate,
        "-f", "mp3",
        str(output_path),
    ]


def _pcm_bytes(samples: np.ndarray) -> bytes:
    """Convert a 1-D float32 ndarray to little-endian float32 PCM bytes.

    We require the array to already be ``<f4``; the cast is defensive
    so a buggy binding cannot accidentally hand us float64.
    """
    if samples.size == 0:
        return b""
    arr = np.asarray(samples, dtype="<f4").reshape(-1)
    # ``tobytes`` is a C-level call that respects the array dtype; the
    # explicit copy makes sure we never rely on the input buffer's
    # lifetime once we hand the bytes to ffmpeg's stdin.
    return arr.tobytes()


def _silence_bytes(sample_rate: int, ms: int) -> bytes:
    """Return ``ms`` milliseconds of zero PCM bytes for the given rate.

    Used to pad between TTS segments so concatenated output does not
    glue audio back-to-back.
    """
    if ms <= 0:
        return b""
    n_samples = int(sample_rate * ms / 1000)
    if n_samples <= 0:
        return b""
    return b"\x00\x00\x00\x00" * n_samples


def _ensure_workdir(workdir: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)


def _cleanup_stale_tempfiles(workdir: Path, ttl_s: int) -> int:
    """Unlink any ``*.tmp.mp3`` in ``workdir`` older than ``ttl_s``.

    Returns the number of files removed. Safe to call on a fresh
    directory: returns 0 and does nothing. Errors per file are
    swallowed (we do not want a single permission error to block
    startup); they are reported via stderr only.
    """
    if not workdir.is_dir():
        return 0
    now = time.time()
    removed = 0
    for entry in workdir.iterdir():
        if not entry.is_file():
            continue
        if not entry.name.endswith(".tmp.mp3"):
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if now - mtime < ttl_s:
            continue
        try:
            entry.unlink()
            removed += 1
        except OSError:
            # Best-effort; the next request will overwrite this path
            # with a fresh uuid anyway.
            pass
    return removed


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------

class TtsService:
    """Glue between the request handler, the engine, and ffmpeg."""

    def __init__(self, engine: TtsEngine, config: TtsConfig) -> None:
        if config.max_waiting < 0:
            raise ValueError(
                f"max_waiting must be >= 0, got {config.max_waiting}"
            )
        self._engine = engine
        self._config = config
        # Counter + lane state, all protected by ``_state_lock``.
        self._state_lock = asyncio.Lock()
        self._active = 0
        self._waiting = 0
        # Single inference lane. ``asyncio.Lock`` provides FIFO
        # ordering for waiters.
        self._lane = asyncio.Lock()
        # Detached worker tasks (HTTP request was cancelled but the
        # worker still holds the lane). We keep references so they
        # are not garbage-collected mid-run.
        self._orphaned_tasks: Set[asyncio.Task[Any]] = set()
        _ensure_workdir(config.workdir)
        self._reaped_on_start = _cleanup_stale_tempfiles(
            config.workdir, config.temp_file_ttl_s,
        )

    # -- Properties used by the FastAPI layer ---------------------------

    @property
    def workdir(self) -> Path:
        return self._config.workdir

    @property
    def bitrate(self) -> str:
        return self._config.bitrate

    @property
    def sample_rate(self) -> int:
        return int(self._engine.sample_rate)

    @property
    def reaped_on_start(self) -> int:
        """How many stale temp files we removed at startup."""
        return int(self._reaped_on_start)

    @property
    def max_inflight(self) -> int:
        return int(self._config.max_inflight)

    async def busy(self) -> int:
        """Current number of in-flight inferences (0 or 1)."""
        async with self._state_lock:
            return self._active

    async def queued(self) -> int:
        """Current number of requests waiting for the inference lane."""
        async with self._state_lock:
            return self._waiting

    # -- Counter helpers ------------------------------------------------

    def _new_request_id(self) -> str:
        return uuid.uuid4().hex

    # -- Sync worker ----------------------------------------------------

    def _sync_generate(
        self,
        segments: List[str],
        speed: float,
        sample_rate: int,
        bitrate: str,
        silence_ms: int,
        ffmpeg_timeout_s: float,
        request_id: str,
        sid: Optional[int] = None,
    ) -> Path:
        """Blocking worker: run inference + ffmpeg, return final MP3 path.

        On any failure the temp file is unlinked before raising.
        On success the temp file is atomically renamed to the final
        path. Concatenated PCM from every segment (+ inter-segment
        silence) is piped to ffmpeg via stdin; ffmpeg writes the
        single MP3 to disk.
        """
        tmp_path = self._config.workdir / f"{request_id}.tmp.mp3"
        final_path = self._config.workdir / f"{request_id}.mp3"

        # Make sure we are starting from a clean slate even if a
        # previous crashed request left a stale .tmp behind.
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

        cmd = _build_ffmpeg_cmd(sample_rate, bitrate, tmp_path)
        proc: Optional[subprocess.Popen[bytes]] = None
        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except FileNotFoundError as e:
                # ffmpeg not on PATH.
                raise InferenceError(f"ffmpeg not found on PATH") from e

            try:
                assert proc.stdin is not None
                for seg in segments:
                    audio = self._engine.generate(seg, speed=speed, sid=sid)
                    if audio.size > 0:
                        chunk = _pcm_bytes(audio)
                        try:
                            proc.stdin.write(chunk)
                        except BrokenPipeError as e:
                            # ffmpeg exited early; surface its stderr.
                            raise InferenceError(
                                "ffmpeg stdin closed early"
                            ) from e
                    if silence_ms > 0:
                        sil = _silence_bytes(sample_rate, silence_ms)
                        if sil:
                            try:
                                proc.stdin.write(sil)
                            except BrokenPipeError as e:
                                raise InferenceError(
                                    "ffmpeg stdin closed early (silence pad)"
                                ) from e

                # Close the pipe to signal end-of-input to ffmpeg. We
                # then set ``proc.stdin = None`` so that the subsequent
                # ``communicate()`` does NOT try to close (and flush) a
                # file that is already closed. This is the pattern
                # documented in the Python stdlib for "I already wrote
                # everything; just wait for the child to finish".
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                proc.stdin = None  # type: ignore[assignment]

                # Wait for ffmpeg to drain and exit. The timeout here
                # is bounded: a 60s hang is a stuck ffmpeg, not a
                # legitimate long encode.
                try:
                    _, stderr = proc.communicate(timeout=ffmpeg_timeout_s)
                except subprocess.TimeoutExpired as e:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    raise InferenceError(
                        f"ffmpeg timed out after {ffmpeg_timeout_s}s"
                    ) from e

                if proc.returncode != 0:
                    err_tail = (
                        stderr.decode(errors="replace")[:FFMPEG_STDERR_TAIL]
                        if stderr
                        else ""
                    )
                    raise InferenceError(
                        f"ffmpeg failed (rc={proc.returncode}): {err_tail}"
                    )

                if (
                    not tmp_path.exists()
                    or tmp_path.stat().st_size == 0
                ):
                    raise InferenceError(
                        "ffmpeg exited 0 but produced an empty/missing output file"
                    )

                # Atomic rename to the final path.
                os.replace(tmp_path, final_path)
                return final_path

            except BaseException:
                # Any failure (engine, ffmpeg, timeout, cancellation):
                # clean up the temp file. We intentionally do NOT remove
                # the final path here because it does not exist yet on
                # this failure path.
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                try:
                    if proc is not None and proc.poll() is None:
                        proc.kill()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                except Exception:
                    pass
                raise

        except InferenceError:
            raise
        except Exception as e:  # noqa: BLE001
            # Convert anything else to InferenceError so the API layer
            # never sees a raw exception with internal detail.
            raise InferenceError(f"inference failed: {type(e).__name__}") from e

    # -- Async entry point --------------------------------------------

    async def generate_mp3(
        self,
        segments: List[str],
        *,
        speed: float,
        sid: Optional[int] = None,
    ) -> tuple[Path, str]:
        """Synthesise ``segments`` and return (final MP3 path, request id).

        Raises:
          * :class:`QueueFullError` IMMEDIATELY if the active+waiting
            count is already at the hard ceiling.
          * :class:`InferenceError` on engine/ffmpeg failure.
        """
        if not segments:
            raise InferenceError("no segments to synthesise")
        request_id = self._new_request_id()

        # 1) Atomic admission. We do this UNDER the state lock so the
        #    active+waiting check is race-free across coroutines.
        async with self._state_lock:
            if self._active + self._waiting >= self._config.max_inflight:
                raise QueueFullError(
                    f"queue full: active={self._active} "
                    f"waiting={self._waiting} max={self._config.max_inflight}"
                )
            self._waiting += 1

        # 2) Spawn a background task that owns the lane. Even if the
        #    HTTP request is cancelled (client disconnect, etc.) the
        #    task keeps running and releases the lane on completion.
        #    The lane cannot leak.
        try:
            worker_task: asyncio.Task[Path] = asyncio.create_task(
                self._lane_worker(segments, speed, request_id, sid=sid),
                name=f"tts-lane-{request_id[:8]}",
            )
        except BaseException:
            # Couldn't even create the task (event loop shutting down?).
            # Release the counter so the queue doesn't leak.
            async with self._state_lock:
                self._waiting -= 1
            raise

        try:
            final_path = await worker_task
            return final_path, request_id
        except BaseException:
            # Detach: the worker task continues to run; we do NOT
            # cancel it. The lane is held until the worker finishes.
            # We hold a strong reference to the task so it is not
            # garbage-collected mid-run, and register a callback to
            # clean up the reference when it finally completes.
            if not worker_task.done():
                self._orphaned_tasks.add(worker_task)
                worker_task.add_done_callback(self._orphaned_tasks.discard)
            raise

    async def _lane_worker(
        self,
        segments: List[str],
        speed: float,
        request_id: str,
        sid: Optional[int] = None,
    ) -> Path:
        """Owns the single inference lane for one request.

        Order of operations:
          a. Acquire ``_lane`` (FIFO across waiters).
          b. Decrement ``waiting``, increment ``active``.
          c. Run the worker thread WITHOUT an async timeout.
          d. Decrement ``active``, release ``_lane``.

        Even if the awaiter is cancelled, the lane is only released
        after the worker (which we never cancel) finishes.
        """
        # (a) Acquire the lane. If we are cancelled while waiting,
        # release the counter and propagate.
        try:
            await self._lane.acquire()
        except BaseException:
            async with self._state_lock:
                self._waiting -= 1
            raise

        # (b) Transition waiting -> active. The lane is now held by
        # us; no other request can start.
        async with self._state_lock:
            self._waiting -= 1
            self._active = 1

        try:
            # (c) Run the worker. NO async timeout. The native
            # sherpa_onnx call is not cancellable; the only bounded
            # wait is the ffmpeg subprocess finalisation (60s default).
            final_path = await asyncio.to_thread(
                self._sync_generate,
                segments,
                float(speed),
                self.sample_rate,
                str(self._config.bitrate),
                int(self._config.inter_segment_silence_ms),
                float(self._config.ffmpeg_timeout_s),
                str(request_id),
                sid,
            )
            return final_path
        finally:
            # (d) ALWAYS release. The lane is released LAST so a
            # waiter that observes the lock becoming available can
            # never race with our state counter update.
            async with self._state_lock:
                self._active = 0
            self._lane.release()

    # -- Cleanup helpers (used by lifespan and BackgroundTask) ----------

    def remove_final(self, request_id: str) -> None:
        """Unlink the final MP3 for ``request_id``. Idempotent."""
        path = self._config.workdir / f"{request_id}.mp3"
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def reap_stale(self) -> int:
        """Manually trigger stale-temp cleanup. Returns count removed."""
        return _cleanup_stale_tempfiles(
            self._config.workdir, self._config.temp_file_ttl_s,
        )
