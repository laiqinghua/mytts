"""
app/engine.py
=============
Thin wrapper around :class:`sherpa_onnx.OfflineTts` for the FP32 Melo
zh_en checkpoint. The wrapper exists so the rest of the service can
depend on a small, typed surface (``TtsEngine`` Protocol) and tests can
swap in a fake without touching sherpa_onnx native code.

The engine:
  * Loads the FP32 checkpoint exactly once at startup.
  * Uses ``provider="cpu"`` with a configurable thread count.
  * Calls ``config.validate()`` after construction; sherpa_onnx 1.13.4
    returns a Python ``True`` on success and ``False`` on failure, so we
    apply ``bool(...)`` and raise a clear ``RuntimeError`` when it is
    falsy. (An earlier draft of this file treated the result as a
    string message and raised on truthy, which inverted the check.)
  * Exposes :pyattr:`sample_rate` so the ffmpeg pipeline matches.
  * Uses the object-form ``GenerationConfig`` (sid / speed /
    silence_scale), never kwargs -- this is the recommended forward
    compatible call style.
  * Calls ``self._tts.generate(text, cfg)`` with POSITIONAL arguments
    only. The binding 1.13.4 rejects keyword-style calls like
    ``generate(text=..., config=...)``; the kwargs are also fragile to
    future renames. (An earlier draft used ``text=text, config=cfg``
    kwargs which crashed at runtime.)

Import of ``sherpa_onnx`` is lazy so that simply importing
``app.engine`` (e.g. for type-checking or unit tests with a fake
engine) does not require the native binary.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

# scripts/ is not a wheel package, so ``scripts.benchmark_model`` is not
# importable via the normal package machinery. We mirror what the test
# conftest does: prepend the absolute ``scripts/`` directory to
# ``sys.path`` at module load. This is the smallest change that lets
# the production code and the test code agree on the helper layout.
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

# Now safe to import the Phase 0 helpers we reuse.
from benchmark_model import check_model_files  # noqa: E402  (sys.path tweak above)


class TtsEngine(Protocol):
    """Minimal contract the service depends on.

    A real implementation is :class:`SherpaOnnxTtsEngine`; tests can
    substitute any object that satisfies this protocol.
    """

    sample_rate: int

    def generate(self, text: str, *, speed: float, sid: int = 0) -> np.ndarray:
        """Synthesise ``text`` to a 1-D float32 numpy array of mono PCM samples."""
        ...


def _build_generation_config(
    sherpa_onnx: Any,
    *,
    sid: int,
    speed: float,
    silence_scale: float,
) -> Any:
    """Build a ``sherpa_onnx.GenerationConfig`` object.

    ``silence_scale`` only exists on VITS-style backends; we set it
    defensively and swallow AttributeError so future sherpa-onnx
    versions that move the field cannot break us.
    """
    cfg = sherpa_onnx.GenerationConfig()
    cfg.sid = int(sid)
    cfg.speed = float(speed)
    try:
        cfg.silence_scale = float(silence_scale)
    except AttributeError:
        pass
    return cfg


class SherpaOnnxTtsEngine:
    """FP32 VITS Melo zh_en engine, lazy sherpa_onnx import."""

    def __init__(
        self,
        *,
        model_dir: Path,
        threads: int = 2,
        sid: int = 0,
        silence_scale: float = 0.2,
    ) -> None:
        if threads < 1:
            raise ValueError(f"threads must be >= 1, got {threads}")

        # Import here so module import is cheap and tests can run
        # without the native binary present.
        import sherpa_onnx  # lazy: heavy native import

        # ``check_model_files`` is module-level (see sys.path tweak
        # above). It enforces the full file-set + LFS-pointer /
        # size validation rules that the downloader also enforces.
        onnx_path = check_model_files(Path(model_dir), variant="fp32")

        vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig()
        vits_cfg.model = onnx_path.as_posix()
        vits_cfg.lexicon = (Path(model_dir) / "lexicon.txt").as_posix()
        vits_cfg.tokens = (Path(model_dir) / "tokens.txt").as_posix()
        # Intentionally NOT setting vits_cfg.data_dir: sherpa-onnx >=
        # 1.12.15 locates the dict/ directory automatically.

        model_cfg = sherpa_onnx.OfflineTtsModelConfig()
        model_cfg.provider = "cpu"
        model_cfg.num_threads = int(threads)
        model_cfg.debug = False
        model_cfg.vits = vits_cfg

        cfg = sherpa_onnx.OfflineTtsConfig()
        cfg.model = model_cfg
        cfg.rule_fsts = ",".join([
            (Path(model_dir) / "phone.fst").as_posix(),
            (Path(model_dir) / "date.fst").as_posix(),
            (Path(model_dir) / "number.fst").as_posix(),
        ])
        cfg.max_num_sentences = 1

        # sherpa_onnx 1.13.4's ``OfflineTtsConfig.validate()`` returns a
        # bool: ``True`` if the configuration is valid, ``False`` if it
        # is not. The previous version of this file assumed a string
        # message and raised on truthy, which inverted the check.
        # Apply ``bool()`` so we correctly treat ``True`` as success.
        try:
            is_valid = bool(cfg.validate())
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"sherpa_onnx.OfflineTtsConfig.validate() raised: {e}"
            ) from e
        if not is_valid:
            raise RuntimeError(
                "sherpa_onnx.OfflineTtsConfig.validate() returned False "
                "(configuration rejected by sherpa_onnx)"
            )

        self._tts = sherpa_onnx.OfflineTts(cfg)
        self.sample_rate = int(self._tts.sample_rate)
        self._sid = int(sid)
        self._silence_scale = float(silence_scale)
        self._model_dir = Path(model_dir)
        self._onnx_path = onnx_path

    def generate(self, text: str, *, speed: float, sid: Optional[int] = None) -> np.ndarray:
        """Synthesise ``text`` to a 1-D ``<f4`` numpy array.

        sherpa_onnx 1.13.4 returns ``audio.samples`` as a Python
        ``list`` of Python ``float`` -- NOT a numpy ndarray. Calling
        ``.tobytes()`` on a list raises ``AttributeError``; we route
        the conversion through ``np.asarray(..., dtype=np.float32)``
        so it works for lists, ndarrays, and any future array-like.
        The final cast is to little-endian float32 (``<f4``) so the
        ffmpeg ``-f f32le`` decoder sees a consistent byte layout
        regardless of host endianness.
        """
        if not text or not text.strip():
            return np.zeros(0, dtype=np.float32)

        # Lazy import: this is on the hot path, so we keep it inside
        # the function body but it is still a single C-level call.
        import sherpa_onnx  # lazy: heavy native import

        cfg = _build_generation_config(
            sherpa_onnx,
            sid=self._sid if sid is None else int(sid),
            speed=float(speed),
            silence_scale=self._silence_scale,
        )
        # sherpa_onnx 1.13.4 requires POSITIONAL arguments here.
        # ``generate(text=..., config=...)`` raises TypeError.
        audio = self._tts.generate(text, cfg)

        # Normalise to <f4 1-D. ``audio.samples`` is a Python list of
        # Python floats; ``np.asarray(..., dtype=np.float32)`` is the
        # canonical conversion. The ``.reshape(-1)`` flattens any
        # accidental 2-D layout the binding might return.
        samples = audio.samples
        arr = np.asarray(samples, dtype=np.dtype("<f4")).reshape(-1)
        return arr

