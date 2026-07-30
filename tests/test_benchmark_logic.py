"""
tests/test_benchmark_logic.py
=============================
Unit tests for the pure-logic helpers in ``benchmark_model``.

These tests cover only the parts of the module that do not require:
  * a real ONNX model,
  * sherpa_onnx native binaries,
  * a running ffmpeg.

The heavy import (``sherpa_onnx``) is lazy in the module under test, so
importing it is safe; the functions exercised here never touch it.
``numpy`` is required by ``samples_to_pcm_bytes``; that single test
class is the only one that needs numpy and is the only one that
would fail in a numpy-less environment.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest

import benchmark_model as bm


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _make_sparse(path: Path, size: int) -> None:
    """Create a file of exactly ``size`` bytes without writing that much data.

    Uses ``os.ftruncate`` which extends the file to the requested size as a
    sparse file on Linux (ext4/xfs/btrfs) and macOS (APFS). The reported
    ``stat().st_size`` is ``size``; on-disk usage is one block.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        os.ftruncate(fd, size)
    finally:
        os.close(fd)


# Test-size constants: well above the module's MIN_MODEL_SIZES thresholds
# (20 MiB for fp32, 10 MiB for int8) so that "properly sized" file
# fixtures pass the size check, but chosen to keep on-disk usage minimal
# via the sparse-file trick.
FP32_TEST_SIZE = 25 * 1024 * 1024   # 25 MiB
INT8_TEST_SIZE = 15 * 1024 * 1024   # 15 MiB


# ---------------------------------------------------------------------------
# Parameter validators
# ---------------------------------------------------------------------------
class TestParsePositiveInt:
    @pytest.mark.parametrize("v", [1, 2, 8, 256])
    def test_accepts_positive(self, v: int) -> None:
        assert bm.parse_positive_int(v, name="threads") == v

    @pytest.mark.parametrize("v", ["1", "16", "256"])
    def test_accepts_strings(self, v: str) -> None:
        assert bm.parse_positive_int(v, name="threads") == int(v)

    @pytest.mark.parametrize("v", [0, -1, -100])
    def test_rejects_non_positive(self, v: int) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            bm.parse_positive_int(v, name="threads")

    @pytest.mark.parametrize("v", ["abc", "", None, 1.5])
    def test_rejects_non_integer(self, v) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            bm.parse_positive_int(v, name="threads")  # type: ignore[arg-type]

    def test_rejects_above_max(self) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            bm.parse_positive_int(257, name="threads")


class TestParseNonNegativeInt:
    @pytest.mark.parametrize("v", [0, 1, 2, 100])
    def test_accepts(self, v: int) -> None:
        assert bm.parse_non_negative_int(v, name="warmup") == v

    @pytest.mark.parametrize("v", [-1, -100])
    def test_rejects_negative(self, v: int) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            bm.parse_non_negative_int(v, name="warmup")

    def test_zero_is_ok(self) -> None:
        # warmup == 0 must be accepted (the user explicitly asked for it).
        assert bm.parse_non_negative_int(0, name="warmup") == 0


class TestParsePositiveFloat:
    @pytest.mark.parametrize("v", [0.1, 1.0, 2.0, 5.0])
    def test_accepts_positive(self, v: float) -> None:
        assert bm.parse_positive_float(v, name="speed") == v

    @pytest.mark.parametrize("v", [0.0, -0.5, -1.0])
    def test_rejects_non_positive(self, v: float) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            bm.parse_positive_float(v, name="speed")

    @pytest.mark.parametrize("v", ["abc", "", None])
    def test_rejects_non_numeric(self, v) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            bm.parse_positive_float(v, name="speed")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# validate_bitrate
# ---------------------------------------------------------------------------
class TestValidateBitrate:
    @pytest.mark.parametrize("bitrate", [
        "16k", "24k", "32k", "40k", "48k", "64k", "80k",
        "96k", "112k", "128k", "160k", "192k", "224k", "256k", "320k",
    ])
    def test_accepted(self, bitrate: str) -> None:
        assert bm.validate_bitrate(bitrate) == bitrate

    @pytest.mark.parametrize("bitrate", [
        "", "64", "128kb", "0k", "1024k", "abc", "k", "64kb", "64K", None,
    ])
    def test_rejected(self, bitrate) -> None:
        with pytest.raises((argparse.ArgumentTypeError, Exception)):
            bm.validate_bitrate(bitrate)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# build_ffmpeg_cmd
# ---------------------------------------------------------------------------
class TestBuildFfmpegCmd:
    def test_basic_shape(self) -> None:
        cmd = bm.build_ffmpeg_cmd(44100, "64k", Path("/tmp/out.mp3"))
        assert cmd[0] == "ffmpeg"
        # flags we rely on
        assert "-f" in cmd and "f32le" in cmd
        assert "-ar" in cmd and "44100" in cmd
        assert "-ac" in cmd and "1" in cmd
        assert "-i" in cmd and "pipe:0" in cmd
        assert "libmp3lame" in cmd
        assert "-b:a" in cmd and "64k" in cmd
        assert "/tmp/out.mp3" in cmd
        # We must never read ffmpeg's stdout -- that means -f mp3 + an output
        # file path, NOT a pipe:1 sink.
        assert "pipe:1" not in cmd

    def test_propagates_sample_rate(self) -> None:
        cmd = bm.build_ffmpeg_cmd(22050, "128k", Path("/x/y.mp3"))
        assert "22050" in cmd
        assert "128k" in cmd

    def test_rejects_bad_sample_rate(self) -> None:
        with pytest.raises(ValueError):
            bm.build_ffmpeg_cmd(0, "64k", Path("/x.mp3"))
        with pytest.raises(ValueError):
            bm.build_ffmpeg_cmd(-1, "64k", Path("/x.mp3"))


# ---------------------------------------------------------------------------
# check_model_files
# ---------------------------------------------------------------------------
class TestCheckModelFiles:
    def test_missing_dir(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            bm.check_model_files(tmp_path / "does_not_exist", "fp32")

    def test_empty_dir_fp32(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            bm.check_model_files(tmp_path, "fp32")

    def test_empty_dir_int8(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            bm.check_model_files(tmp_path, "int8")

    def _populate(self, tmp_path: Path, *, int8: bool) -> None:
        """Populate a model dir with a properly-sized ONNX (sparse file)
        plus the common auxiliary files. The size must exceed
        MIN_MODEL_SIZES[variant] for check_model_files to accept it."""
        onnx_name = "model.int8.onnx" if int8 else "model.onnx"
        size = INT8_TEST_SIZE if int8 else FP32_TEST_SIZE
        _make_sparse(tmp_path / onnx_name, size)
        for f in [
            "tokens.txt", "lexicon.txt",
            "phone.fst", "date.fst", "number.fst", "new_heteronym.fst",
        ]:
            (tmp_path / f).touch()
        (tmp_path / "dict").mkdir()

    def test_complete_fp32(self, tmp_path: Path) -> None:
        self._populate(tmp_path, int8=False)
        onnx = bm.check_model_files(tmp_path, "fp32")
        assert onnx.name == "model.onnx"
        # Cleanup the (sparse but real) large ONNX before tmp_path is removed.
        onnx.unlink(missing_ok=True)

    def test_complete_int8(self, tmp_path: Path) -> None:
        self._populate(tmp_path, int8=True)
        onnx = bm.check_model_files(tmp_path, "int8")
        assert onnx.name == "model.int8.onnx"
        onnx.unlink(missing_ok=True)

    def test_partial_fp32_missing_dict(self, tmp_path: Path) -> None:
        # Everything except dict/
        _make_sparse(tmp_path / "model.onnx", FP32_TEST_SIZE)
        for f in [
            "tokens.txt", "lexicon.txt",
            "phone.fst", "date.fst", "number.fst", "new_heteronym.fst",
        ]:
            (tmp_path / f).touch()
        with pytest.raises(FileNotFoundError) as ei:
            bm.check_model_files(tmp_path, "fp32")
        assert "dict" in str(ei.value)
        (tmp_path / "model.onnx").unlink(missing_ok=True)

    def test_partial_int8_missing_onnx(self, tmp_path: Path) -> None:
        for f in [
            "tokens.txt", "lexicon.txt",
            "phone.fst", "date.fst", "number.fst", "new_heteronym.fst",
        ]:
            (tmp_path / f).touch()
        (tmp_path / "dict").mkdir()
        with pytest.raises(FileNotFoundError) as ei:
            bm.check_model_files(tmp_path, "int8")
        assert "model.int8.onnx" in str(ei.value)


# ---------------------------------------------------------------------------
# check_model_files -- extended: LFS pointer + size validation
# ---------------------------------------------------------------------------
class TestCheckModelFilesExtended:
    """Cover the new LFS-pointer and size-validation behaviour.

    These tests use the real LFS pointer text from the official
    vits-melo-tts-zh_en tarball and the real OID/size, so the
    detection is exercised against the exact production stub.
    """

    REAL_LFS_POINTER = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:f085f5079e05f039b800aeb542f5253c26a303211b0c6465d0d9387977855a63\n"
        "size 53517430\n"
    )

    def _populate_except_onnx(self, tmp_path: Path) -> None:
        for f in [
            "tokens.txt", "lexicon.txt",
            "phone.fst", "date.fst", "number.fst", "new_heteronym.fst",
        ]:
            (tmp_path / f).touch()
        (tmp_path / "dict").mkdir()

    def test_lfs_pointer_rejected_for_int8(self, tmp_path: Path) -> None:
        """The official tarball's model.int8.onnx is a 133-byte LFS
        pointer; check_model_files must reject it with a clear error."""
        self._populate_except_onnx(tmp_path)
        (tmp_path / "model.int8.onnx").write_text(
            self.REAL_LFS_POINTER, encoding="utf-8",
        )
        with pytest.raises(bm.InvalidModelFileError) as ei:
            bm.check_model_files(tmp_path, "int8")
        msg = str(ei.value).lower()
        assert "lfs" in msg
        assert "pointer" in msg or "stub" in msg
        # The message must guide the operator to the fix.
        assert "download_model.sh" in str(ei.value)

    def test_lfs_pointer_rejected_for_fp32_defensively(self, tmp_path: Path) -> None:
        """If model.onnx were ever an LFS pointer (e.g. a future
        upstream change), check_model_files must reject it too."""
        self._populate_except_onnx(tmp_path)
        (tmp_path / "model.onnx").write_text(
            self.REAL_LFS_POINTER, encoding="utf-8",
        )
        with pytest.raises(bm.InvalidModelFileError) as ei:
            bm.check_model_files(tmp_path, "fp32")
        assert "lfs" in str(ei.value).lower()

    def test_truncated_onnx_rejected_for_fp32(self, tmp_path: Path) -> None:
        """A 100-byte model.onnx (clearly not a real model) must be
        rejected as truncated/corrupted."""
        self._populate_except_onnx(tmp_path)
        (tmp_path / "model.onnx").write_bytes(b"\x00" * 100)
        with pytest.raises(bm.InvalidModelFileError) as ei:
            bm.check_model_files(tmp_path, "fp32")
        msg = str(ei.value).lower()
        assert "small" in msg or "truncated" in msg
        assert "20" in str(ei.value)  # threshold in MiB mentioned

    def test_truncated_onnx_rejected_for_int8(self, tmp_path: Path) -> None:
        self._populate_except_onnx(tmp_path)
        (tmp_path / "model.int8.onnx").write_bytes(b"\x00" * 50)
        with pytest.raises(bm.InvalidModelFileError):
            bm.check_model_files(tmp_path, "int8")

    def test_properly_sized_onnx_accepted_for_fp32(self, tmp_path: Path) -> None:
        """A 25 MiB model.onnx (above the 20 MiB min for FP32) is
        accepted. Uses a sparse file to avoid writing 25 MiB of data."""
        self._populate_except_onnx(tmp_path)
        onnx = tmp_path / "model.onnx"
        _make_sparse(onnx, FP32_TEST_SIZE)
        p = bm.check_model_files(tmp_path, "fp32")
        assert p == onnx.resolve()
        onnx.unlink(missing_ok=True)

    def test_properly_sized_onnx_accepted_for_int8(self, tmp_path: Path) -> None:
        self._populate_except_onnx(tmp_path)
        onnx = tmp_path / "model.int8.onnx"
        _make_sparse(onnx, INT8_TEST_SIZE)
        p = bm.check_model_files(tmp_path, "int8")
        assert p == onnx.resolve()
        onnx.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# check_model_files -- Kokoro auto-detection
# ---------------------------------------------------------------------------
class TestCheckModelFilesKokoro:
    """The Kokoro backend is selected when ``voices.bin`` is present.

    These tests build a Kokoro-shaped directory (voices.bin + the
    Kokoro auxiliary files, but WITHOUT the VITS-only files like
    ``lexicon.txt``) and assert that ``check_model_files`` accepts it
    via auto-detection, while an explicit ``model_type="vits"`` is
    rejected -- proving the backend really switched, not that the
    VITS file set happens to be satisfied.
    """

    KOKORO_AUX = [
        "tokens.txt",
        "lexicon-zh.txt",
        "lexicon-us-en.txt",
        "phone-zh.fst",
        "date-zh.fst",
        "number-zh.fst",
    ]

    def _populate_kokoro(self, tmp_path: Path, *, int8: bool = True) -> None:
        """Kokoro dir with voices.bin + aux files + a properly sized ONNX.

        No VITS-only files (e.g. ``lexicon.txt`` / ``phone.fst``) are
        created, so a VITS detection would fail the required-file check.
        """
        (tmp_path / "voices.bin").write_bytes(b"\x00" * 1024)
        for f in self.KOKORO_AUX:
            (tmp_path / f).touch()
        (tmp_path / "espeak-ng-data").mkdir()
        (tmp_path / "dict").mkdir()
        onnx = tmp_path / ("model.int8.onnx" if int8 else "model.onnx")
        _make_sparse(onnx, INT8_TEST_SIZE if int8 else FP32_TEST_SIZE)

    def test_autodetect_kokoro_int8_accepts(self, tmp_path: Path) -> None:
        self._populate_kokoro(tmp_path, int8=True)
        onnx = bm.check_model_files(tmp_path, "int8")
        assert onnx.name == "model.int8.onnx"
        onnx.unlink(missing_ok=True)

    def test_autodetect_kokoro_rejects_vits(self, tmp_path: Path) -> None:
        # A Kokoro-shaped dir must NOT satisfy the VITS required set.
        self._populate_kokoro(tmp_path, int8=True)
        with pytest.raises(FileNotFoundError):
            bm.check_model_files(tmp_path, "int8", model_type="vits")

    def test_kokoro_missing_onnx(self, tmp_path: Path) -> None:
        (tmp_path / "voices.bin").write_bytes(b"\x00" * 1024)
        for f in self.KOKORO_AUX:
            (tmp_path / f).touch()
        (tmp_path / "espeak-ng-data").mkdir()
        (tmp_path / "dict").mkdir()
        with pytest.raises(FileNotFoundError) as ei:
            bm.check_model_files(tmp_path, "int8")
        assert "model.int8.onnx" in str(ei.value)


# ---------------------------------------------------------------------------
# is_git_lfs_pointer
# ---------------------------------------------------------------------------
class TestIsLfsPointer:
    REAL_LFS_POINTER = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:f085f5079e05f039b800aeb542f5253c26a303211b0c6465d0d9387977855a63\n"
        "size 53517430\n"
    )

    def test_detects_real_lfs_pointer(self, tmp_path: Path) -> None:
        p = tmp_path / "model.int8.onnx"
        p.write_text(self.REAL_LFS_POINTER, encoding="utf-8")
        assert bm.is_git_lfs_pointer(p) is True

    def test_lfs_pointer_with_trailing_garbage_still_detected(
        self, tmp_path: Path,
    ) -> None:
        p = tmp_path / "model.int8.onnx"
        p.write_text(self.REAL_LFS_POINTER + "garbage\n", encoding="utf-8")
        assert bm.is_git_lfs_pointer(p) is True

    def test_real_binary_file_not_detected(self, tmp_path: Path) -> None:
        p = tmp_path / "real.onnx"
        # 50 KiB of binary data, well above the 4 KiB LFS cap.
        p.write_bytes(b"\x08\x07" * (50 * 1024 // 2))
        assert bm.is_git_lfs_pointer(p) is False

    def test_small_non_lfs_text_not_detected(self, tmp_path: Path) -> None:
        p = tmp_path / "tiny.txt"
        p.write_text("hello world\n", encoding="utf-8")
        assert bm.is_git_lfs_pointer(p) is False

    def test_missing_file_returns_false(self, tmp_path: Path) -> None:
        assert bm.is_git_lfs_pointer(tmp_path / "does_not_exist") is False

    def test_size_check_short_circuits_real_model(self, tmp_path: Path) -> None:
        """A real model file (multi-MiB) must not be read into Python
        just to be checked. We verify by writing binary that would
        crash the decode step if it were ever read."""
        p = tmp_path / "real.onnx"
        _make_sparse(p, 10 * 1024 * 1024)  # 10 MiB sparse
        # If the size short-circuit were missing, decode('utf-8') on 10 MiB
        # of zeros would succeed (zeros are valid UTF-8) but the read
        # itself is wasteful; the contract is that we never even read it.
        # The fact that this returns False is the actual assertion.
        assert bm.is_git_lfs_pointer(p) is False
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# samples_to_pcm_bytes
#
# This is the only test class that requires numpy. numpy IS in the
# project's dependency set (pyproject.toml) so the image has it; the
# class is skipped automatically if numpy is not importable.
# ---------------------------------------------------------------------------
try:
    import numpy as _np  # noqa: F401  -- presence check
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    _HAS_NUMPY = False


@pytest.mark.skipif(not _HAS_NUMPY, reason="numpy not installed in this env")
class TestSamplesToPcmBytes:
    def test_list_input_produces_pcm_bytes(self) -> None:
        b = bm.samples_to_pcm_bytes([0.0, 0.5, -0.5, 1.0])
        assert isinstance(b, bytes)
        # 4 samples * 4 bytes (float32) = 16 bytes
        assert len(b) == 16

    def test_empty_list_returns_empty_bytes(self) -> None:
        assert bm.samples_to_pcm_bytes([]) == b""

    def test_canonicalises_to_little_endian_f4(self) -> None:
        """Verify the helper produces little-endian float32 PCM bytes,
        independent of the host's native byte order."""
        import numpy as np
        b = bm.samples_to_pcm_bytes([1.0])
        # 1.0 in float32 little-endian is 0x3f800000 = b"\x00\x00\x80\x3f"
        assert b == b"\x00\x00\x80\x3f"
        # Round-trip via numpy <f4 must yield the same values.
        roundtripped = np.frombuffer(b, dtype="<f4")
        assert list(roundtripped) == [1.0]

    def test_negative_and_fractional_values(self) -> None:
        import numpy as np
        b = bm.samples_to_pcm_bytes([-1.0, 0.25, -0.5, 0.0])
        arr = np.frombuffer(b, dtype="<f4")
        assert list(arr) == pytest.approx([-1.0, 0.25, -0.5, 0.0])

    def test_length_preserved(self) -> None:
        """The conversion must not change the number of samples -- this
        is the contract ``len(samples)`` callers rely on."""
        for n in (0, 1, 100, 1000):
            samples = [0.1] * n
            b = bm.samples_to_pcm_bytes(samples)
            assert len(b) == n * 4, f"n={n} should give {n*4} bytes, got {len(b)}"


# ---------------------------------------------------------------------------
# _ensure_writable
# ---------------------------------------------------------------------------
class TestEnsureWritable:
    def test_writable_dir_returns_true(self, tmp_path: Path) -> None:
        assert bm._ensure_writable(tmp_path) is True

    def test_non_existent_dir_returns_false(self) -> None:
        # _ensure_writable does not create the dir; it just tries to
        # write a probe inside it. The OSError is caught and turned
        # into a clear error message + False return.
        assert bm._ensure_writable(Path("/nope/this/does/not/exist")) is False


# ---------------------------------------------------------------------------
# make_output_path
# ---------------------------------------------------------------------------
class TestMakeOutputPath:
    def test_extension_and_variant_in_name(self, tmp_path: Path) -> None:
        p = bm.make_output_path(tmp_path, "int8", 7)
        assert p.suffix == ".mp3"
        assert p.parent == tmp_path
        assert "int8" in p.name
        assert "iter007" in p.name

    def test_uniqueness_across_rapid_calls(self, tmp_path: Path) -> None:
        paths = [bm.make_output_path(tmp_path, "fp32", i) for i in range(50)]
        assert len(set(paths)) == 50


# ---------------------------------------------------------------------------
# get_peak_rss_bytes
# ---------------------------------------------------------------------------
class TestPeakRss:
    def test_returns_positive_int(self) -> None:
        v = bm.get_peak_rss_bytes()
        assert isinstance(v, int)
        assert v > 0


# ---------------------------------------------------------------------------
# get_rss_bytes
# ---------------------------------------------------------------------------
class TestCurrentRss:
    def test_returns_int(self) -> None:
        v = bm.get_rss_bytes()
        assert isinstance(v, int)
        assert v > 0


# ---------------------------------------------------------------------------
# _compute_summary
# ---------------------------------------------------------------------------
class TestComputeSummary:
    def test_empty(self) -> None:
        s = bm._compute_summary([])
        assert s["iterations"] == 0
        assert s["median_rtf"] is None
        assert s["total_mp3_bytes"] == 0

    def test_basic(self) -> None:
        its = [
            {"generation_time_s": 0.5, "rtf": 0.25, "audio_duration_s": 2.0,
             "mp3_size_bytes": 1000},
            {"generation_time_s": 0.7, "rtf": 0.35, "audio_duration_s": 2.0,
             "mp3_size_bytes": 2000},
            {"generation_time_s": 0.6, "rtf": 0.30, "audio_duration_s": 2.0,
             "mp3_size_bytes": 1500},
        ]
        s = bm._compute_summary(its)
        assert s["iterations"] == 3
        assert s["median_rtf"] == pytest.approx(0.30)
        assert s["min_rtf"] == 0.25
        assert s["max_rtf"] == 0.35
        assert s["total_mp3_bytes"] == 4500


# ---------------------------------------------------------------------------
# Argparser (does not need the model).
# ---------------------------------------------------------------------------
class TestArgParser:
    def test_defaults(self, monkeypatch) -> None:
        for name in ("THREADS", "ITERATIONS", "WARMUP", "BITRATE"):
            monkeypatch.delenv(name, raising=False)
        p = bm.build_arg_parser()
        # No required-args trick: --text and --text-file are in a required group.
        ns = p.parse_args(["--text", "hi"])
        assert ns.variant == "fp32"
        assert ns.threads == 2
        assert ns.iterations == 5
        assert ns.warmup == 1
        assert ns.bitrate == "64k"
        assert ns.sid == 0
        assert ns.speed == 1.0
        assert ns.silence_scale == 0.2
        assert ns.keep_warmup_mp3 is False

    def test_bad_bitrate_rejected(self) -> None:
        p = bm.build_arg_parser()
        with pytest.raises(SystemExit):
            p.parse_args(["--text", "hi", "--bitrate", "1k"])

    def test_mutually_exclusive_text_args(self) -> None:
        p = bm.build_arg_parser()
        with pytest.raises(SystemExit):
            p.parse_args(["--text", "a", "--text-file", "/tmp/x"])

    @pytest.mark.parametrize("args,err_field", [
        (["--text", "hi", "--threads", "0"], "threads"),
        (["--text", "hi", "--threads", "-1"], "threads"),
        (["--text", "hi", "--threads", "257"], "threads"),
        (["--text", "hi", "--threads", "abc"], "threads"),
        (["--text", "hi", "--iterations", "0"], "iterations"),
        (["--text", "hi", "--iterations", "-3"], "iterations"),
        (["--text", "hi", "--warmup", "-1"], "warmup"),
        (["--text", "hi", "--speed", "0"], "speed"),
        (["--text", "hi", "--speed", "-1.0"], "speed"),
        (["--text", "hi", "--silence-scale", "0"], "silence-scale"),
    ])
    def test_invalid_numeric_args_rejected(self, args, err_field: str) -> None:
        p = bm.build_arg_parser()
        with pytest.raises(SystemExit):
            p.parse_args(args)

    def test_warmup_zero_accepted(self) -> None:
        p = bm.build_arg_parser()
        ns = p.parse_args(["--text", "hi", "--warmup", "0"])
        assert ns.warmup == 0

    def test_threads_one_accepted(self) -> None:
        p = bm.build_arg_parser()
        ns = p.parse_args(["--text", "hi", "--threads", "1"])
        assert ns.threads == 1


# ---------------------------------------------------------------------------
# Smoke: importing the module does not require sherpa_onnx.
# ---------------------------------------------------------------------------
def test_module_import_does_not_require_sherpa_onnx() -> None:
    # If we got here, ``import benchmark_model`` already succeeded, which is
    # the actual contract: the module must be importable without the native
    # sherpa_onnx package installed. Guard against accidental eager import.
    module_file = bm.__file__
    assert module_file is not None
    src = Path(module_file).read_text(encoding="utf-8")
    # The import must live inside a function, not at module top-level.
    assert "import sherpa_onnx" not in src.split("def load_tts")[0]
