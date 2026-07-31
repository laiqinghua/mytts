"""
tests/test_voices.py
====================
Unit tests for ``app.voices`` -- the voice-name -> speaker-id mapping
and the ``resolve_voice_sid`` resolver. Pure logic, no model or ffmpeg.
"""

from __future__ import annotations

import pytest

from app.voices import KOKORO_SID_MAX, VOICE_NAME_TO_SID, resolve_voice_sid


class TestVoiceMapping:
    def test_known_names_resolve(self) -> None:
        assert VOICE_NAME_TO_SID["af_heart"] == 3
        assert VOICE_NAME_TO_SID["zf_xiaoxiao"] == 48
        assert VOICE_NAME_TO_SID["am_michael"] == 16

    def test_mapping_is_monotonic_and_unique(self) -> None:
        """The canonical mapping must be a clean 0..N-1 bijection so the
        names line up with the model's voices.bin ordering."""
        sids = sorted(VOICE_NAME_TO_SID.values())
        assert sids == list(range(len(sids)))
        assert len(set(sids)) == len(sids)

    def test_kokoro_sid_max_matches_voice_count(self) -> None:
        # 103 speakers total (sid 0..102); named voices are a prefix.
        assert KOKORO_SID_MAX == 102
        assert len(VOICE_NAME_TO_SID) <= KOKORO_SID_MAX + 1


class TestResolveVoiceSid:
    def test_name_maps_case_insensitively(self) -> None:
        assert resolve_voice_sid("AF_HEART") == 3
        assert resolve_voice_sid("Zf_XiaoXiao") == 48

    def test_integer_string_is_direct_sid(self) -> None:
        assert resolve_voice_sid("31") == 31
        assert resolve_voice_sid("0") == 0

    def test_unknown_name_falls_back_to_default(self) -> None:
        assert resolve_voice_sid("bogus-voice", default_sid=7) == 7

    def test_empty_or_none_falls_back(self) -> None:
        assert resolve_voice_sid("", default_sid=5) == 5
        assert resolve_voice_sid(None, default_sid=5) == 5

    def test_default_is_zero_when_unspecified(self) -> None:
        assert resolve_voice_sid("bogus") == 0
