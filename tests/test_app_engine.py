"""
tests/test_app_engine.py
========================
Pure-logic tests for :mod:`app.engine` that exercise the wiring of
``sherpa_onnx`` without requiring the native binary.

A fake ``sherpa_onnx`` module is installed into ``sys.modules``
before importing :mod:`app.engine`. The fake records every call so
the tests can assert:

  * ``OfflineTtsConfig.validate()`` returning ``True`` does NOT raise.
  * ``OfflineTtsConfig.validate()`` returning ``False`` DOES raise
    a clear ``RuntimeError`` (the previous version of this file
    treated the result as a string message and raised on truthy,
    which inverted the check).
  * ``self._tts.generate(text, cfg)`` is called with POSITIONAL
    arguments (the binding 1.13.4 rejects ``text=...`` / ``config=...``
    kwargs). The test inspects the call record to verify.
  * ``audio.samples`` (a Python list of Python floats) is converted
    to a 1-D ``<f4`` ndarray via ``np.asarray``.

These tests are pure logic: no model file, no ffmpeg, no async
machinery.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Iterator, List, Optional

import numpy as np
import pytest

# Ensure ``app`` is importable from the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Fake sherpa_onnx module
# ---------------------------------------------------------------------------

class _FakeVitsConfig:
    """Records attribute writes so the test can inspect them."""

    def __init__(self) -> None:
        self.model: str = ""
        self.lexicon: str = ""
        self.tokens: str = ""
        self.data_dir: Optional[str] = None


class _FakeModelConfig:
    def __init__(self) -> None:
        self.provider: str = ""
        self.num_threads: int = 0
        self.debug: bool = False
        self.vits: Optional[_FakeVitsConfig] = None


class _FakeOfflineTtsConfig:
    """A stand-in for ``sherpa_onnx.OfflineTtsConfig``.

    The ``_validate_returns`` attribute is the value ``validate()``
    will return. The engine code now applies ``bool()`` and treats
    falsy as failure.
    """

    # Class-level instance tracker; assigned in the fixture.
    instances: List["_FakeOfflineTtsConfig"] = []

    def __init__(self) -> None:
        self.model: Optional[_FakeModelConfig] = None
        self.rule_fsts: str = ""
        self.max_num_sentences: int = 0
        self._validate_returns: Any = True
        self._validate_raises: Optional[BaseException] = None
        self.validate_calls: int = 0
        _FakeOfflineTtsConfig.instances.append(self)

    def validate(self) -> Any:
        self.validate_calls += 1
        if self._validate_raises is not None:
            raise self._validate_raises
        return self._validate_returns


class _FakeOfflineTts:
    """Stand-in for ``sherpa_onnx.OfflineTts``.

    Every call to ``generate`` records the call as a dict so the
    test can assert positional-argument semantics.
    """

    instances: List["_FakeOfflineTts"] = []

    def __init__(self, config: Any) -> None:
        self.config = config
        self.sample_rate: int = 16000
        # Use a list of dicts rather than tuples so each entry has
        # named fields and the LSP / runtime are both happy.
        self.generate_calls: List[dict] = []
        _FakeOfflineTts.instances.append(self)

    def generate(self, text: Any, gen_config: Any = None) -> "_FakeAudio":
        # Record the call so the test can inspect the call style.
        self.generate_calls.append({"text": text, "config": gen_config})
        return _FakeAudio()


class _FakeAudio:
    """Stand-in for ``sherpa_onnx``'s generated audio.

    Note: ``samples`` is a Python list of Python floats, NOT a
    numpy ndarray. This matches the sherpa_onnx 1.13.4 binding.
    """

    def __init__(self) -> None:
        self.samples: List[float] = [0.0, 0.5, -0.5, 1.0]
        self.sample_rate: int = 16000


class _FakeGenerationConfig:
    def __init__(self) -> None:
        self.sid: int = 0
        self.speed: float = 1.0
        self.silence_scale: float = 0.2


class _FakeSherpaOnnxModule(types.ModuleType):
    """``sherpa_onnx`` module replacement that records everything."""

    def __init__(self) -> None:
        super().__init__("sherpa_onnx")
        self.OfflineTtsVitsModelConfig = _FakeVitsConfig
        self.OfflineTtsModelConfig = _FakeModelConfig
        self.OfflineTtsConfig = _FakeOfflineTtsConfig
        self.OfflineTts = _FakeOfflineTts
        self.GenerationConfig = _FakeGenerationConfig
        self.configs_built: List[Any] = []


@pytest.fixture
def fake_sherpa(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeSherpaOnnxModule]:
    """Install a fake sherpa_onnx into sys.modules for the test.

    Also clears the class-level call recorders so the test gets a
    clean slate.
    """
    _FakeOfflineTts.instances.clear()
    _FakeOfflineTtsConfig.instances.clear()
    fake = _FakeSherpaOnnxModule()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    # Force a re-import of app.engine so it picks up the fake.
    for mod in list(sys.modules):
        if mod == "app.engine" or mod.startswith("app.engine."):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    yield fake
    _FakeOfflineTts.instances.clear()
    _FakeOfflineTtsConfig.instances.clear()


# ---------------------------------------------------------------------------
# Engine construction
# ---------------------------------------------------------------------------

def _build_fake_model_dir(root: Path) -> Path:
    """Create a sparse 25 MiB model.onnx + the common auxiliary files.

    The engine's ``check_model_files`` enforces ``MIN_MODEL_SIZES``
    (20 MiB for FP32), so a 0-byte stub would be rejected.
    """
    import os
    root.mkdir(parents=True, exist_ok=True)
    onnx = root / "model.onnx"
    fd = os.open(onnx, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        os.ftruncate(fd, 25 * 1024 * 1024)
    finally:
        os.close(fd)
    for f in [
        "tokens.txt", "lexicon.txt",
        "phone.fst", "date.fst", "number.fst", "new_heteronym.fst",
    ]:
        (root / f).touch()
    (root / "dict").mkdir()
    return root


class TestSherpaOnnxTtsEngineConstruction:
    def test_validate_true_constructs_engine(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """``cfg.validate()`` returning ``True`` must succeed."""
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        engine = SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        assert engine.sample_rate == 16000
        assert len(_FakeOfflineTts.instances) == 1
        # validate() was called exactly once.
        assert _FakeOfflineTtsConfig.instances[-1].validate_calls == 1

    def test_validate_false_raises_clear_runtime_error(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """``cfg.validate()`` returning ``False`` must raise.

        The previous version of this file treated the result as a
        string and raised on truthy, which meant ``True`` -> error.
        We now apply ``bool()`` and raise on falsy.
        """
        from app.engine import SherpaOnnxTtsEngine

        # Wire the fake to return False on validate().
        def _patched_init(self: _FakeOfflineTtsConfig) -> None:
            _FakeOfflineTtsConfig.__dict__  # noqa: B018  (touch for ref)
            self.model = None
            self.rule_fsts = ""
            self.max_num_sentences = 0
            self._validate_returns = False
            self._validate_raises = None
            self.validate_calls = 0

        _FakeOfflineTtsConfig.__init__ = _patched_init  # type: ignore[assignment]

        model_dir = _build_fake_model_dir(tmp_path / "model")
        with pytest.raises(RuntimeError) as ei:
            SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        msg = str(ei.value).lower()
        assert "validate" in msg
        assert "false" in msg

    def test_validate_raises_is_wrapped(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """A native-side exception from ``validate()`` is wrapped."""
        from app.engine import SherpaOnnxTtsEngine

        def _patched_init(self: _FakeOfflineTtsConfig) -> None:
            self.model = None
            self.rule_fsts = ""
            self.max_num_sentences = 0
            self._validate_returns = True
            self._validate_raises = RuntimeError("native boom")
            self.validate_calls = 0

        _FakeOfflineTtsConfig.__init__ = _patched_init  # type: ignore[assignment]

        model_dir = _build_fake_model_dir(tmp_path / "model")
        with pytest.raises(RuntimeError, match="native boom"):
            SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)

    def test_no_data_dir_set(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """The engine does NOT set ``vits.data_dir`` (sherpa-onnx locates
        the dict/ directory automatically)."""
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        # The last OfflineTtsConfig built is the one used.
        cfg = _FakeOfflineTtsConfig.instances[-1]
        assert cfg.model is not None
        vits = cfg.model.vits
        assert vits is not None
        assert vits.data_dir is None  # we never set it

    def test_uses_cpu_provider_with_threads(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        SherpaOnnxTtsEngine(model_dir=model_dir, threads=4)
        cfg = _FakeOfflineTtsConfig.instances[-1]
        assert cfg.model is not None
        assert cfg.model.provider == "cpu"
        assert cfg.model.num_threads == 4
        assert cfg.model.debug is False
        assert cfg.max_num_sentences == 1

    def test_rule_fsts_contains_phone_date_number(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        cfg = _FakeOfflineTtsConfig.instances[-1]
        paths = cfg.rule_fsts.split(",")
        names = [Path(p).name for p in paths]
        assert "phone.fst" in names
        assert "date.fst" in names
        assert "number.fst" in names
        # new_heteronym.fst is intentionally NOT in rule_fsts.
        assert "new_heteronym.fst" not in names


# ---------------------------------------------------------------------------
# generate() positional-argument contract
# ---------------------------------------------------------------------------

class TestSherpaOnnxTtsEngineGenerate:
    def test_generate_called_with_positional_args(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """``self._tts.generate(text, cfg)`` must use POSITIONAL args.

        sherpa_onnx 1.13.4 rejects ``generate(text=..., config=...)``.
        The previous version of this file used keyword args and
        crashed at runtime.
        """
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        engine = SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)

        engine.generate("你好世界", speed=1.0)

        tts = _FakeOfflineTts.instances[-1]
        assert len(tts.generate_calls) == 1
        call = tts.generate_calls[0]
        # The call must have text and config as POSITIONAL args, not
        # keyword args. The fake records them as a dict; we just need
        # to confirm both arrived and the call succeeded.
        assert call["text"] == "你好世界"
        assert call["config"] is not None
        # Speed / sid / silence_scale were set on the GenerationConfig.
        cfg = call["config"]
        assert cfg.sid == 0
        assert cfg.speed == pytest.approx(1.0)
        assert cfg.silence_scale == pytest.approx(0.2)

    def test_generate_returns_f4_1d_array(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """``generate()`` returns a 1-D ``<f4`` numpy array, even when
        the binding hands us a Python list of Python floats."""
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        engine = SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        out = engine.generate("hi", speed=1.0)
        assert isinstance(out, np.ndarray)
        assert out.ndim == 1
        assert out.dtype == np.dtype("<f4")
        # The fake has 4 samples in its .samples list.
        assert out.shape == (4,)
        # Values match (within float32 precision).
        np.testing.assert_array_almost_equal(
            out, np.array([0.0, 0.5, -0.5, 1.0], dtype="<f4"),
        )

    def test_generate_empty_text_returns_empty_array(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        engine = SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        out = engine.generate("   ", speed=1.0)
        assert isinstance(out, np.ndarray)
        assert out.shape == (0,)
        # The fake engine was NOT called for empty input.
        tts = _FakeOfflineTts.instances[-1]
        assert len(tts.generate_calls) == 0

    def test_speed_propagates_to_generation_config(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        engine = SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        engine.generate("hi", speed=1.3)
        cfg = _FakeOfflineTts.instances[-1].generate_calls[-1]["config"]
        assert cfg.speed == pytest.approx(1.3)

    def test_custom_sid_overrides_default(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        from app.engine import SherpaOnnxTtsEngine

        model_dir = _build_fake_model_dir(tmp_path / "model")
        engine = SherpaOnnxTtsEngine(model_dir=model_dir, threads=2, sid=7)
        engine.generate("hi", speed=1.0, sid=3)
        cfg = _FakeOfflineTts.instances[-1].generate_calls[-1]["config"]
        assert cfg.sid == 3


# ---------------------------------------------------------------------------
# Reject invalid model dir at construction time
# ---------------------------------------------------------------------------

class TestSherpaOnnxTtsEngineRejectsBadModel:
    def test_missing_dir(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        from app.engine import SherpaOnnxTtsEngine

        with pytest.raises(FileNotFoundError):
            SherpaOnnxTtsEngine(
                model_dir=tmp_path / "nope", threads=2,
            )

    def test_lfs_pointer_rejected(
        self, fake_sherpa: _FakeSherpaOnnxModule, tmp_path: Path,
    ) -> None:
        """A model.int8.onnx that is an LFS pointer must be rejected.

        Even though the engine targets FP32, ``check_model_files``
        first validates the directory layout; an LFS pointer for the
        FP32 checkpoint is equally invalid.
        """
        from app.engine import SherpaOnnxTtsEngine
        from benchmark_model import InvalidModelFileError

        model_dir = _build_fake_model_dir(tmp_path / "model")
        # Overwrite the FP32 ONNX with a tiny LFS pointer.
        (model_dir / "model.onnx").write_text(
            "version https://git-lfs.github.com/spec/v1\n"
            "oid sha256:abc\nsize 12345\n",
            encoding="utf-8",
        )
        with pytest.raises(InvalidModelFileError) as ei:
            SherpaOnnxTtsEngine(model_dir=model_dir, threads=2)
        assert "lfs" in str(ei.value).lower()
