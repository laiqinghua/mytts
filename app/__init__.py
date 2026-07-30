"""
app/
====
Phase 1 HTTP TTS service for sherpa-onnx Kokoro TTS (multi-lang v1.1).

Public surface (stable, re-exported here):
  * :func:`app.main.create_app` -- the FastAPI application factory used
    by both the production uvicorn entrypoint and the test suite.

Everything else inside this package is implementation detail. The split
into separate modules exists purely to keep the moving parts small and
unit-testable without the native sherpa_onnx binary:

  * :mod:`app.config`  -- constants + env-var overrides
  * :mod:`app.text`    -- pure text segmentation
  * :mod:`app.engine`  -- wraps ``sherpa_onnx.OfflineTts`` (Kokoro multi-lang v1.1 / VITS)
  * :mod:`app.service` -- single-lane inference queue + ffmpeg glue
  * :mod:`app.main`    -- FastAPI routes, lifespan, metrics
"""

from __future__ import annotations

__all__ = ["create_app"]
