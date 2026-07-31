"""
tests/test_app_api.py
=====================
End-to-end-ish tests for the FastAPI app, run via ``TestClient``.

We do NOT load sherpa_onnx or a real TTS model. Instead:
  * A ``FakeEngine`` is plugged into ``app.state.engine`` via the
    ``engine_factory`` seam on :func:`app.main.create_app`.
  * ``subprocess.Popen`` is monkey-patched so the service spawns
    a fake ffmpeg that writes a deterministic "MP3" payload.

Covered behaviour:
  * ``GET /live`` is always 200.
  * ``GET /ready`` reflects engine load state AND warmup state
    (200 vs 503). The body is sanitized: no model path, no raw
    engine error string.
  * ``GET /health/live`` and ``GET /health/ready`` are aliases.
  * ``GET /metrics`` exposes counters AND busy/queued/max_inflight.
  * ``POST /v1/tts`` happy path returns audio/mpeg with the expected
    bytes; counter increments; BackgroundTask deletes the temp file
    after the response.
  * ``POST /v1/tts`` validation: empty text, oversize text, speed out
    of range, missing field, extra ``bitrate`` field -> 4xx; counter
    increments.
  * ``POST /v1/tts`` 503 path: when the engine failed to load.
  * ``POST /v1/tts`` 429 path: when the service raises ``QueueFullError``.
  * bitrate is NOT accepted in the request body (server-pinned 64k).
  * Inflight counter is ALWAYS decremented (try/finally).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest

# Make the repo root + scripts/ importable.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# FastAPI's TestClient is the canonical in-process test harness. It
# depends on httpx; both are pulled in via the ``dev`` extra so they
# are available inside the container but NOT on the developer host.
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from app.config import (  # noqa: E402
    HARD_SEGMENT_CHARS,
    MAX_SPEED,
    MAX_TEXT_CHARS,
    MIN_SPEED,
    SOFT_SEGMENT_CHARS,
    TtsConfig,
)
from app.main import Metrics, create_app  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeEngine:
    def __init__(
        self,
        sample_rate: int = 16000,
        samples_per_segment: int = 800,
        *,
        raise_exc: Optional[BaseException] = None,
        delay_s: float = 0.0,
    ) -> None:
        self.sample_rate = sample_rate
        self._n = samples_per_segment
        self._raise = raise_exc
        self._delay = delay_s
        self.calls: List[dict] = []
        # Concurrency tracking.
        self._in_flight: int = 0
        self._max_in_flight: int = 0

    def generate(self, text: str, *, speed: float, sid: int = 0) -> np.ndarray:
        self._in_flight += 1
        self._max_in_flight = max(self._max_in_flight, self._in_flight)
        try:
            # Mirror the real engine: None means "use the default sid".
            sid_val = 0 if sid is None else int(sid)
            self.calls.append({"text": text, "speed": float(speed), "sid": sid_val})
            if self._delay > 0:
                time.sleep(self._delay)
            if self._raise is not None:
                raise self._raise
            t = np.arange(self._n, dtype=np.float32) / float(self.sample_rate)
            return (0.1 * np.sin(2 * np.pi * 800.0 * t)).astype(np.float32)
        finally:
            self._in_flight -= 1

    @property
    def max_in_flight(self) -> int:
        return self._max_in_flight


class FakeStdin:
    def __init__(self, parent: "FakePopen") -> None:
        self._p = parent
        self._buf = bytearray()

    def write(self, data: bytes) -> int:
        self._buf.extend(data)
        self._p.bytes_written += len(data)
        return len(data)

    def close(self) -> None:
        pass

    @property
    def buffer(self) -> bytes:
        return bytes(self._buf)


class FakePopen:
    instances: List["FakePopen"] = []

    def __init__(self, cmd, *, stdin=None, stdout=None, stderr=None, **kwargs):
        self.cmd = list(cmd)
        self.stdin = FakeStdin(self) if stdin is subprocess.PIPE else None
        self.stdout = stdout
        self.stderr = None
        self._stderr_text = b""
        self.returncode: Optional[int] = None
        self.killed = False
        self.bytes_written = 0
        self.output_payload = b"ID3\x04\x00\x00\x00\x00\x00\x00FAKE_MP3"
        FakePopen.instances.append(self)

    def communicate(self, timeout=None):
        if self.stdin is not None:
            self.stdin.close()
        out_path = self.cmd[-1] if self.cmd else None
        if out_path and not out_path.startswith("-"):
            try:
                Path(out_path).write_bytes(self.output_payload)
            except OSError:
                pass
        self.returncode = 0
        return (b"", b"")

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout=None):
        return self.returncode or 0

    def poll(self):
        return self.returncode


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _reset_fake_popen():
    FakePopen.instances.clear()
    yield
    FakePopen.instances.clear()


@pytest.fixture(autouse=True)
def _patch_popen(monkeypatch):
    monkeypatch.setattr("app.service.subprocess.Popen", FakePopen)
    yield


def _make_app(
    tmp_path: Path,
    *,
    engine: Optional[FakeEngine] = None,
    engine_factory=None,
    ffmpeg_timeout_s: float = 60.0,
    max_waiting: int = 8,
    warmup_enabled: bool = False,  # default off in tests (no model loaded)
    metrics: Optional[Metrics] = None,
):
    cfg = TtsConfig(
        model_dir=tmp_path / "fake_model",
        workdir=tmp_path / "work",
        ffmpeg_timeout_s=ffmpeg_timeout_s,
        temp_file_ttl_s=60,
        max_waiting=max_waiting,
        warmup_enabled=warmup_enabled,
    )
    (tmp_path / "fake_model").mkdir(parents=True, exist_ok=True)
    (tmp_path / "work").mkdir(parents=True, exist_ok=True)
    if engine is None:
        engine = FakeEngine()

    def factory(_cfg: TtsConfig):
        return engine

    return create_app(
        config=cfg,
        metrics=metrics or Metrics(),
        engine_factory=engine_factory or factory,
    )


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoints:
    def test_live_always_200(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.get("/live")
            assert r.status_code == 200
            assert r.text.strip() == "ok"

    def test_health_live_alias(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.get("/health/live")
            assert r.status_code == 200
            assert r.text.strip() == "ok"

    def test_ready_200_when_engine_loaded_no_warmup(
        self, tmp_path: Path,
    ) -> None:
        app = _make_app(tmp_path, warmup_enabled=False)
        with TestClient(app) as client:
            r = client.get("/ready")
            assert r.status_code == 200
            body = r.json()
            assert body["ready"] is True
            assert body["engine_loaded"] is True
            assert body["warmup_done"] is True  # disabled == done
            assert body["sample_rate"] == 16000
            # Sanitized: no model_dir, no engine_error.
            assert "model_dir" not in body
            assert "engine_error" not in body

    def test_ready_503_when_engine_load_failed(self, tmp_path: Path) -> None:
        def bad_factory(_cfg):
            raise RuntimeError("simulated model load failure")

        app = _make_app(tmp_path, engine_factory=bad_factory)
        with TestClient(app) as client:
            r = client.get("/ready")
            assert r.status_code == 503
            body = r.json()
            assert body["ready"] is False
            assert body["engine_loaded"] is False
            # Sanitized: the raw exception string is NOT exposed.
            assert "simulated model load failure" not in json.dumps(body)
            assert "model_dir" not in body
            assert "engine_error" not in body
            # A sanitized hint IS provided.
            assert "hint" in body

    def test_ready_503_when_warmup_failed(self, tmp_path: Path) -> None:
        """If the engine loaded but the warmup failed, /ready is 503."""
        # Engine loads fine, but the warmup text causes a SegmentationError
        # in segment_text? No, segment_text never raises on str input. We
        # simulate the failure by raising in the engine on a specific text.
        class WarmupFailEngine(FakeEngine):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
            def generate(self, text, *, speed, sid=0):
                if "warmup" in text:
                    raise RuntimeError("warmup kaboom")
                return super().generate(text, speed=speed, sid=sid)

        # We need the engine_factory to return the WarmupFailEngine, and
        # warmup_enabled=True so the lifespan runs the warmup.
        engine = WarmupFailEngine()
        cfg = TtsConfig(
            model_dir=tmp_path / "fake_model",
            workdir=tmp_path / "work",
            ffmpeg_timeout_s=60.0,
            temp_file_ttl_s=60,
            max_waiting=8,
            warmup_enabled=True,
            warmup_text="warmup please",
        )
        (tmp_path / "fake_model").mkdir(parents=True, exist_ok=True)
        (tmp_path / "work").mkdir(parents=True, exist_ok=True)

        def factory(_cfg):
            return engine

        app = create_app(config=cfg, metrics=Metrics(), engine_factory=factory)
        with TestClient(app) as client:
            r = client.get("/ready")
            assert r.status_code == 503
            body = r.json()
            assert body["engine_loaded"] is True
            assert body["warmup_done"] is False
            # Sanitized: warmup error string NOT in body.
            assert "warmup kaboom" not in json.dumps(body)

    def test_metrics_renders(self, tmp_path: Path) -> None:
        metrics = Metrics()
        metrics.requests_total = 7
        metrics.requests_429_total = 1
        app = _make_app(tmp_path, metrics=metrics)
        with TestClient(app) as client:
            r = client.get("/metrics")
            assert r.status_code == 200
            text = r.text
            assert "mytts_requests_total 7" in text
            assert "mytts_requests_429_total 1" in text
            # busy / queued / max_inflight also present.
            assert "mytts_busy" in text
            assert "mytts_queued" in text
            assert "mytts_max_inflight" in text


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

class TestSynthesizeHappyPath:
    def test_returns_audio_mpeg(self, tmp_path: Path) -> None:
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "你好世界", "speed": 1.0})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("audio/mpeg")
        # The fake ffmpeg payload is recognised bytes.
        assert r.content.startswith(b"ID3")

    def test_engine_received_correct_args(self, tmp_path: Path) -> None:
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "你好世界", "speed": 1.2})
        assert r.status_code == 200
        assert len(engine.calls) >= 1
        for c in engine.calls:
            assert c["speed"] == pytest.approx(1.2)
            assert c["sid"] == 0

    def test_one_ffmpeg_per_request(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            client.post("/v1/tts", json={"text": "你好世界今天天气很好", "speed": 1.0})
            client.post("/v1/tts", json={"text": "再见", "speed": 1.0})
        assert len(FakePopen.instances) == 2

    def test_temp_file_cleaned_by_background_task(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "你好", "speed": 1.0})
        assert r.status_code == 200
        workdir = app.state.config.workdir
        leftovers = list(workdir.glob("*.mp3"))
        assert leftovers == [], f"leftover mp3 files: {leftovers}"

    def test_counters_increment(self, tmp_path: Path) -> None:
        metrics = Metrics()
        app = _make_app(tmp_path, metrics=metrics)
        with TestClient(app) as client:
            client.post("/v1/tts", json={"text": "你好", "speed": 1.0})
        assert metrics.requests_total == 1
        assert metrics.requests_4xx_total == 0
        assert metrics.requests_5xx_total == 0
        assert metrics.inference_seconds_count == 1
        assert metrics.inference_seconds_total > 0
        assert metrics.mp3_bytes_streamed_total > 0
        # inflight is back to 0 after the response.
        assert metrics.requests_inflight == 0

    def test_fixed_bitrate_is_64k(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "你好", "speed": 1.0})
        assert r.status_code == 200
        cmd = FakePopen.instances[0].cmd
        idx = cmd.index("-b:a")
        assert cmd[idx + 1] == "64k"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestSynthesizeValidation:
    def test_empty_text_is_400(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "   ", "speed": 1.0})
        assert r.status_code == 400

    def test_missing_text_is_422(self, tmp_path: Path) -> None:
        # Pydantic validation rejects missing required fields as 422.
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"speed": 1.0})
        assert r.status_code == 422

    def test_speed_below_min_rejected(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "hi", "speed": 0.5})
        assert r.status_code == 422

    def test_speed_above_max_rejected(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "hi", "speed": 2.0})
        assert r.status_code == 422

    def test_oversize_text_is_422(self, tmp_path: Path) -> None:
        """Pydantic's max_length=2000 returns 422 (not 400)."""
        app = _make_app(tmp_path)
        long_text = "啊" * (MAX_TEXT_CHARS + 1)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": long_text, "speed": 1.0})
        # Pydantic's ValidationError is mapped to 422 by FastAPI by default.
        assert r.status_code == 422

    def test_text_at_max_length_accepted(self, tmp_path: Path) -> None:
        """A text of exactly MAX_TEXT_CHARS is accepted (boundary)."""
        app = _make_app(tmp_path)
        text = "啊" * MAX_TEXT_CHARS
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": text, "speed": 1.0})
        assert r.status_code == 200

    def test_extra_bitrate_field_is_rejected_or_ignored(
        self, tmp_path: Path,
    ) -> None:
        """The API does NOT accept a bitrate override. Pydantic
        by default IGNORES extra fields; we test that the recorded
        bitrate is still 64k (not the user-supplied value)."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post(
                "/v1/tts",
                json={"text": "你好", "speed": 1.0, "bitrate": "320k"},
            )
        # Pydantic's default is to ignore extra fields; the request
        # is accepted and the bitrate stays at 64k.
        assert r.status_code == 200
        cmd = FakePopen.instances[0].cmd
        idx = cmd.index("-b:a")
        assert cmd[idx + 1] == "64k"

    def test_validation_increments_4xx_counter(self, tmp_path: Path) -> None:
        metrics = Metrics()
        app = _make_app(tmp_path, metrics=metrics)
        with TestClient(app) as client:
            client.post("/v1/tts", json={"text": "   ", "speed": 1.0})
        assert metrics.requests_total == 1
        assert metrics.requests_4xx_total == 1


# ---------------------------------------------------------------------------
# Engine load failure + queue full
# ---------------------------------------------------------------------------

class TestEngineAndQueueFailures:
    def test_503_when_engine_not_loaded(self, tmp_path: Path) -> None:
        def bad_factory(_cfg):
            raise RuntimeError("simulated load failure")

        app = _make_app(tmp_path, engine_factory=bad_factory)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "hi", "speed": 1.0})
        assert r.status_code == 503
        # The error response is sanitized: no internal exception text.
        body = r.text
        assert "simulated load failure" not in body
        # But it does indicate the kind of failure.
        assert "ready" in body.lower() or "503" in body or "unavailable" in body.lower()

    def test_429_when_queue_full(self, tmp_path: Path) -> None:
        """With a tiny queue (max_waiting=1 -> max_inflight=2), the
        3rd concurrent request gets a 429 IMMEDIATELY (no waiting)."""
        engine = FakeEngine(delay_s=0.20)
        app = _make_app(
            tmp_path, engine=engine, max_waiting=1,
        )
        with TestClient(app) as client:
            import threading
            results: List[Any] = []

            def first() -> None:
                results.append(
                    client.post(
                        "/v1/tts", json={"text": "long", "speed": 1.0},
                    )
                )

            t = threading.Thread(target=first)
            t.start()
            time.sleep(0.05)  # let the first request acquire the lane

            # Second request waits for the lane (max_waiting=1).
            r2 = client.post("/v1/tts", json={"text": "waiter", "speed": 1.0})

            # Third request: queue is full, 429 immediately.
            t0 = time.perf_counter()
            r3 = client.post("/v1/tts", json={"text": "overflow", "speed": 1.0})
            elapsed = time.perf_counter() - t0

            assert r3.status_code == 429
            # The 429 was returned immediately, not after waiting.
            assert elapsed < 0.05, f"3rd request waited {elapsed:.3f}s"

            # Clean up: cancel the in-flight second request so the
            # test doesn't hang waiting for it.
            t.join(timeout=2.0)
        # The 3rd was a 429; r2 was the 2nd which would have succeeded
        # if the first completed, but we don't assert on it because the
        # order of completions in a sync TestClient is brittle.

        # Counters reflect the 429.
        assert app.state.metrics.requests_429_total == 1


# ---------------------------------------------------------------------------
# Inflight counter is always decremented
# ---------------------------------------------------------------------------

class TestInflightCounterAlwaysReleased:
    def test_inflight_decremented_on_engine_failure(
        self, tmp_path: Path,
    ) -> None:
        engine = FakeEngine(raise_exc=RuntimeError("boom"))
        metrics = Metrics()
        app = _make_app(tmp_path, engine=engine, metrics=metrics)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "hi", "speed": 1.0})
        assert r.status_code == 500
        # The inflight counter MUST be back to 0; an unhandled
        # exception must not leave it inflated.
        assert metrics.requests_inflight == 0
        assert metrics.requests_5xx_total == 1

    def test_inflight_decremented_on_validation_error(
        self, tmp_path: Path,
    ) -> None:
        metrics = Metrics()
        app = _make_app(tmp_path, metrics=metrics)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "", "speed": 1.0})
        assert r.status_code == 400
        assert metrics.requests_inflight == 0


# ---------------------------------------------------------------------------
# Segmentation is exercised end-to-end
# ---------------------------------------------------------------------------

class TestSegmentationEndToEnd:
    def test_long_input_is_segmented(self, tmp_path: Path) -> None:
        engine = FakeEngine(samples_per_segment=100)
        app = _make_app(tmp_path, engine=engine)
        text = "啊" * 500
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": text, "speed": 1.0})
        assert r.status_code == 200
        assert len(engine.calls) >= 4

    def test_short_input_single_segment(self, tmp_path: Path) -> None:
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "短文本", "speed": 1.0})
        assert r.status_code == 200
        assert len(engine.calls) == 1


# ---------------------------------------------------------------------------
# Sanitized error responses
# ---------------------------------------------------------------------------

class TestSanitizedErrorResponses:
    def test_500_body_does_not_leak_internal_exception(
        self, tmp_path: Path,
    ) -> None:
        engine = FakeEngine(raise_exc=RuntimeError("secret internal state"))
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "hi", "speed": 1.0})
        assert r.status_code == 500
        # The internal exception text MUST NOT be in the body.
        assert "secret internal state" not in r.text

    def test_503_body_does_not_leak_model_path(
        self, tmp_path: Path,
    ) -> None:
        def bad_factory(_cfg):
            raise RuntimeError(f"cannot open /srv/secret/model")

        app = _make_app(tmp_path, engine_factory=bad_factory)
        with TestClient(app) as client:
            r = client.get("/ready")
        assert r.status_code == 503
        body = r.text
        assert "/srv/secret/model" not in body
        assert "cannot open" not in body


# ---------------------------------------------------------------------------
# OpenAI-compatible TTS endpoint -- POST /v1/audio/speech
# ---------------------------------------------------------------------------

class TestOpenaiCompatibleSpeech:
    """End-to-end tests for the OpenAI TTS compatible endpoint."""

    def test_minimal_request_returns_mp3(self, tmp_path: Path) -> None:
        """Only the required ``input`` field -- everything else uses defaults."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post(
                "/v1/audio/speech",
                json={"model": "tts-1", "input": "你好", "voice": "alloy"},
            )
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("audio/mpeg")
        assert r.content.startswith(b"ID3")  # fake MP3 payload

    def test_full_request_accepted(self, tmp_path: Path) -> None:
        """All OpenAI fields populated."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "gpt-4o-mini-tts",
                "input": "你好世界",
                "voice": "coral",
                "response_format": "mp3",
                "speed": 1.5,
            })
        assert r.status_code == 200

    def test_response_format_opus_silently_downcast(self, tmp_path: Path) -> None:
        """Non-mp3 ``response_format`` is silently served as MP3 (no 422)."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            for fmt in ("opus", "wav", "pcm", "flac", "aac", "garbage"):
                r = client.post("/v1/audio/speech", json={
                    "model": "tts-1", "input": "hi",
                    "voice": "alloy", "response_format": fmt,
                })
                assert r.status_code == 200, f"{fmt} returned {r.status_code}"
                assert r.headers["content-type"].startswith("audio/mpeg"), (
                    f"{fmt} returned wrong content-type"
                )

    def test_speed_above_mytts_max_clamped(self, tmp_path: Path) -> None:
        """speed=3.0 is silently clamped to MAX_SPEED (1.5), not 422."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "hi",
                "voice": "alloy", "speed": 3.0,
            })
        assert r.status_code == 200
        # Engine received the clamped speed.
        assert all(c["speed"] == pytest.approx(MAX_SPEED) for c in engine.calls)

    def test_speed_below_mytts_min_clamped(self, tmp_path: Path) -> None:
        """speed=0.3 is within Pydantic range [0.25, 4.0] but below
        mytts MIN_SPEED=0.7; handler silently clamps to 0.7 instead
        of rejecting."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "hi",
                "voice": "alloy", "speed": 0.3,
            })
        assert r.status_code == 200
        assert all(c["speed"] == pytest.approx(MIN_SPEED) for c in engine.calls)

    def test_speed_below_pydantic_min_rejected(self, tmp_path: Path) -> None:
        """speed=0.1 is below Pydantic ge=0.25 -> 422."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "hi",
                "voice": "alloy", "speed": 0.1,
            })
        assert r.status_code == 422

    def test_speed_above_pydantic_max_rejected(self, tmp_path: Path) -> None:
        """Pydantic le=4.0 catches speed > 4.0 (above OpenAI range)."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "hi",
                "voice": "alloy", "speed": 5.0,
            })
        assert r.status_code == 422

    def test_empty_input_is_400(self, tmp_path: Path) -> None:
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "   ", "voice": "alloy",
            })
        assert r.status_code == 400

    def test_oversize_input_is_422(self, tmp_path: Path) -> None:
        """Pydantic ``max_length=MAX_TEXT_CHARS`` returns 422."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1",
                "input": "啊" * (MAX_TEXT_CHARS + 1),
                "voice": "alloy",
            })
        assert r.status_code == 422

    def test_input_at_max_length_accepted(self, tmp_path: Path) -> None:
        """Boundary: exactly MAX_TEXT_CHARS chars is accepted."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1",
                "input": "啊" * MAX_TEXT_CHARS,
                "voice": "alloy",
            })
        assert r.status_code == 200

    def test_voice_name_maps_to_sid(self, tmp_path: Path) -> None:
        """A known Kokoro voice name is resolved to its canonical sid."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            client.post("/v1/audio/speech", json={
                "model": "any", "input": "你好",
                "voice": "zf_xiaoxiao", "speed": 1.0,
            })
        assert engine.calls[0]["sid"] == 48  # zf_xiaoxiao -> 48

    def test_voice_integer_string_maps_to_sid(self, tmp_path: Path) -> None:
        """A bare integer voice string is treated as a direct sid."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            client.post("/v1/audio/speech", json={
                "model": "any", "input": "你好",
                "voice": "31", "speed": 1.0,
            })
        assert engine.calls[0]["sid"] == 31

    def test_unknown_voice_falls_back_to_default_sid(
        self, tmp_path: Path,
    ) -> None:
        """An unrecognised voice name falls back to the deployment default
        (TTS_SID=0 unless overridden) rather than erroring."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            client.post("/v1/audio/speech", json={
                "model": "any", "input": "你好",
                "voice": "not-a-real-voice", "speed": 1.0,
            })
        assert engine.calls[0]["sid"] == 0

    def test_tts_endpoint_accepts_sid(self, tmp_path: Path) -> None:
        """POST /v1/tts honours an explicit ``sid`` speaker slot."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={
                "text": "你好", "speed": 1.0, "sid": 48,
            })
        assert r.status_code == 200, r.text
        assert engine.calls[0]["sid"] == 48

    def test_tts_endpoint_sid_omitted_uses_default(
        self, tmp_path: Path,
    ) -> None:
        """POST /v1/tts without ``sid`` uses the default slot (sid=0)."""
        engine = FakeEngine()
        app = _make_app(tmp_path, engine=engine)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={"text": "你好", "speed": 1.0})
        assert r.status_code == 200
        assert engine.calls[0]["sid"] == 0

    def test_tts_endpoint_sid_out_of_range_rejected(
        self, tmp_path: Path,
    ) -> None:
        """``sid`` beyond KOKORO_SID_MAX is rejected by Pydantic (422)."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/tts", json={
                "text": "你好", "speed": 1.0, "sid": 999,
            })
        assert r.status_code == 422

    def test_counters_incremented(self, tmp_path: Path) -> None:
        metrics = Metrics()
        app = _make_app(tmp_path, metrics=metrics)
        with TestClient(app) as client:
            client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "你好", "voice": "alloy",
            })
        assert metrics.requests_total == 1
        assert metrics.mp3_bytes_streamed_total > 0
        # inflight back to 0 after response
        assert metrics.requests_inflight == 0

    def test_temp_file_cleaned(self, tmp_path: Path) -> None:
        """BackgroundTask unlinks the MP3 after streaming."""
        app = _make_app(tmp_path)
        with TestClient(app) as client:
            r = client.post("/v1/audio/speech", json={
                "model": "tts-1", "input": "hi", "voice": "alloy",
            })
        assert r.status_code == 200
        leftovers = list(app.state.config.workdir.glob("*.mp3"))
        assert leftovers == [], f"leftover mp3 files: {leftovers}"
