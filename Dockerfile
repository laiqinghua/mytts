# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# mytts image.
#
# Two services share this image (see docker-compose.yml):
#   * the `benchmark` profile  -> runs scripts/run_phase0.sh
#                                 (Phase 0 one-shot benchmark)
#   * the `tts` long-running service -> runs uvicorn app.main:app
#                                      (Phase 1 HTTP TTS service)
#
# The image is shaped so both work without rebuilding:
#   * The project is installed as a wheel (`pip install .[dev]`) which
#     pulls the ``app`` package onto PYTHONPATH.
#   * There is intentionally NO ENTRYPOINT. The default CMD is the
#     benchmark driver (preserves Phase 0 behaviour); docker compose
#     overrides it for the tts service via ``command:``.
#   * ``/app/scripts`` and ``/app/tests`` are world-readable+executable
#     so the dynamic UID that compose injects via ``user:`` can read
#     them.
#   * ``/tmp/mytts-tts`` is the long-running service's per-request
#     temp directory; it is created+chowned at build time so the
#     non-root user has a writable scratch space even when the bind
#     mount is not present.
# ---------------------------------------------------------------------------

FROM python:3.11-slim AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # sherpa-onnx OpenMP runtime
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# OS deps: ffmpeg for MP3 encoding, libgomp1 for OpenMP (sherpa-onnx uses it),
# ca-certificates for HTTPS downloads, curl + xz-utils (for sanity tools).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgomp1 \
        ca-certificates \
        curl \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user. The image never needs root at runtime.
RUN groupadd --system --gid 1001 mytts \
    && useradd  --system --uid 1001 --gid mytts \
                --home-dir /app --shell /usr/sbin/nologin \
                --comment "mytts benchmark user" mytts

WORKDIR /app

# ---- Pre-create mount points + scratch dirs as root ---------------------
# /models is bind-mounted read-only at runtime; pre-create + chown so the
# dynamic UID can read the bind even when it appears later.
# /reports is the benchmark's writable volume mount.
# /tmp/mytts-tts is the TTS service's per-request scratch directory; it
#   must be writable by the runtime user so BackgroundTask unlinks work
#   when the bind mount is not present (e.g. smoke tests inside the
#   image without a host bind).
RUN mkdir -p /models /reports /tmp/mytts-tts \
    && chown -R mytts:mytts /models /reports /tmp/mytts-tts

# ---- Dependency layer (cache-friendly) -----------------------------------
# Copy pyproject + README + app package so setuptools can build the project
# metadata AND find the ``app`` package directory referenced from
# [tool.setuptools]. Without ``app/`` present at install time, setuptools
# fails with "package directory 'app' does not exist".
COPY pyproject.toml README.md /app/
COPY app/     /app/app/
COPY scripts/ /app/scripts/
COPY tests/   /app/tests/

# We use `pip install .[dev]` so the image ships pytest (so it can self-test
# its pure-logic helpers via `python -m pytest /app/tests`) and so the
# ``app`` package is importable from anywhere via PYTHONPATH.
RUN pip install --upgrade pip \
    && pip install ".[dev]" \
    && pip check \
    && chmod +x /app/scripts/*.sh /app/scripts/*.py \
    && chown -R mytts:mytts /app \
    # The compose `user:` directive overrides the in-image USER at runtime
    # so the host's UID/GID is mapped into the container. We therefore
    # make /app world-readable+executable (`a+rX` adds read to all and
    # execute to all only where it already existed, so executable scripts
    # stay executable for everyone) -- this way the dynamic runtime user
    # can read the scripts and traverse the tree even when it does not
    # own /app.
    && chmod -R a+rX /app

# Sanity checks: ffmpeg + python + sherpa_onnx + pytest must be importable.
RUN ffmpeg -version >/dev/null \
    && python -c "import sherpa_onnx, psutil, numpy; print('sherpa_onnx', sherpa_onnx.__version__ if hasattr(sherpa_onnx,'__version__') else 'ok')" \
    && python -c "import fastapi, uvicorn; print('fastapi', fastapi.__version__); print('uvicorn', uvicorn.__version__)" \
    && python -c "import app.main; print('app.main importable')" \
    && python -c "import pytest; print('pytest', pytest.__version__)"

# Drop privileges.
USER mytts

# Model mount is read-only at runtime; reports mount is writable.
VOLUME ["/reports"]

# Default command runs the phase-0 driver script. There is intentionally NO
# ENTRYPOINT so an ad-hoc `python ...` invocation on the command line
# (e.g. `docker compose run benchmark python -m pytest -q /app/tests`)
# replaces the driver cleanly. The long-running TTS service overrides
# this in docker-compose.yml via `command:`.
CMD ["/app/scripts/run_phase0.sh"]
