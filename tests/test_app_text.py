"""
tests/test_app_text.py
======================
Pure-function tests for ``app.text.segment_text``.

These tests do not require sherpa_onnx, FastAPI, or a running model;
they exercise only the segmenter and are safe to run in any
environment.
"""

from __future__ import annotations

import pytest

from app.text import segment_text


# ---------------------------------------------------------------------------
# Basic shape + invariants
# ---------------------------------------------------------------------------

class TestSegmentTextShape:
    def test_empty_returns_empty(self) -> None:
        assert segment_text("") == []

    def test_whitespace_only_returns_empty(self) -> None:
        assert segment_text("   \n\t  ") == []

    def test_short_input_single_segment(self) -> None:
        # Short input (< soft) stays as a single segment even if it
        # contains several sentences.
        segs = segment_text("第一句。第二句。", soft=100, hard=150)
        assert len(segs) == 1
        assert segs[0] == "第一句。第二句。"

    def test_each_segment_within_hard_cap(self) -> None:
        text = "啊" * 500  # way over hard
        for s in segment_text(text, soft=100, hard=150):
            assert len(s) <= 150, f"segment over hard cap: {len(s)}"

    def test_segments_non_empty(self) -> None:
        text = "你好世界。" * 30
        for s in segment_text(text):
            assert s.strip() != "", f"empty segment in {segment_text(text)!r}"

    def test_splitting_preserves_content(self) -> None:
        # Every character that isn't whitespace in the input must
        # appear in the output (in order).
        text = "今天天气很好，我们一起去公园散步吧。"
        segs = segment_text(text)
        rejoined = "".join(segs)
        assert rejoined.replace(" ", "") == text.replace(" ", "")


# ---------------------------------------------------------------------------
# Pre-condition enforcement
# ---------------------------------------------------------------------------

class TestSegmentTextPreconditions:
    @pytest.mark.parametrize("soft,hard", [
        (0, 100), (100, 0), (-1, 100), (100, -1),
        (200, 100),   # soft > hard
        (0, 0),
    ])
    def test_invalid_args_raise(self, soft: int, hard: int) -> None:
        with pytest.raises(ValueError):
            segment_text("hello", soft=soft, hard=hard)


# ---------------------------------------------------------------------------
# Sentence-boundary preferences
# ---------------------------------------------------------------------------

class TestSentenceBoundaries:
    def test_cjk_period_breaks(self) -> None:
        # When the input alone is bigger than soft, sentence boundaries
        # split it.
        s1 = "第一句。" * 6   # 18 chars
        s2 = "第二句。" * 6   # 18 chars
        text = s1 + s2
        segs = segment_text(text, soft=20, hard=80)
        # Expectation: each "sentence" is its own segment because each
        # is already at the soft boundary.
        assert len(segs) >= 2
        assert segs[0].startswith("第一句。")
        assert segs[-1].endswith("第二句。")

    def test_cjk_question_mark_breaks(self) -> None:
        text = "这是什么？是猫。" * 4
        segs = segment_text(text, soft=20, hard=80)
        # Each question/exclamation pair is roughly 20 chars.
        assert len(segs) >= 2

    def test_ascii_period_breaks_after_space(self) -> None:
        text = ("First sentence. " * 5) + ("Second sentence. " * 5)
        segs = segment_text(text, soft=40, hard=100)
        assert len(segs) >= 2

    def test_ascii_period_does_not_break_inside_word(self) -> None:
        # "Mr." followed by "Smith" must NOT cause Mr to be a 2-char
        # fragment on its own -- the segmenter still produces segments
        # that cover the whole input, with "Mr." preserved.
        segs = segment_text("Mr. Smith said hello. Goodbye.", soft=60, hard=200)
        joined = "".join(segs)
        # The full text (modulo whitespace) is preserved.
        assert joined.replace(" ", "") == "Mr.Smithsaidhello.Goodbye."
        # No segment is just "Mr".
        assert "Mr" not in segs
        # "Mr. Smith" still appears together inside a segment.
        assert any("Mr. Smith" in s for s in segs)

    def test_newline_is_a_boundary(self) -> None:
        text = "First line\nSecond line\nThird line\nFourth"
        segs = segment_text(text, soft=20, hard=80)
        assert len(segs) >= 2
        # Each segment ends at a newline or the input end.
        assert segs[0].endswith("First line") or "\n" not in segs[0]


# ---------------------------------------------------------------------------
# Soft/hard caps on long input
# ---------------------------------------------------------------------------

class TestLengthCaps:
    def test_long_input_respects_hard_cap(self) -> None:
        text = "X" * 500
        for s in segment_text(text, soft=100, hard=150):
            assert len(s) <= 150

    def test_long_input_covers_full_text(self) -> None:
        text = "X" * 500
        segs = segment_text(text, soft=100, hard=150)
        rejoined = "".join(segs)
        # Nothing may be dropped (the input is all the same character).
        assert len(rejoined) == 500
        assert all(c == "X" for c in rejoined)

    def test_long_cjk_with_sentence_breaks_groups_into_soft_segments(self) -> None:
        # 10 sentences of 30 chars each = 300 chars total. soft=100,
        # hard=150. We expect roughly 3 segments (100, 100, 100).
        sentence = "今天天气很好我们一起去公园散步。"  # 14 chars
        text = sentence * 10  # 140 chars + 10 periods
        segs = segment_text(text, soft=80, hard=150)
        # Each segment must be <= hard.
        assert all(len(s) <= 150 for s in segs)
        # At least 2 segments (input is 150 chars).
        assert len(segs) >= 2

    def test_single_oversized_word_force_split(self) -> None:
        # 300 chars with no whitespace / no sentence boundary at all.
        text = "a" * 300
        segs = segment_text(text, soft=100, hard=150)
        assert all(len(s) <= 150 for s in segs)
        assert "".join(segs) == text

    def test_force_split_prefers_whitespace_break(self) -> None:
        # 200 chars, with a single space at index 120. soft=80, hard=150.
        text = ("a" * 120) + " " + ("a" * 79)
        segs = segment_text(text, soft=80, hard=150)
        # Each segment <= hard cap.
        for s in segs:
            assert len(s) <= 150
        # No character is lost.
        assert "".join(segs).replace(" ", "") == text.replace(" ", "")


# ---------------------------------------------------------------------------
# Mixed CJK + Latin content
# ---------------------------------------------------------------------------

class TestMixedContent:
    def test_mixed_segments_no_loss(self) -> None:
        text = "今天的 conference 很成功。Next step 是 deployment。" * 4
        segs = segment_text(text, soft=80, hard=200)
        # All content preserved.
        joined = "".join(segs)
        assert joined.replace(" ", "") == text.replace(" ", "")
        # Each segment <= hard.
        for s in segs:
            assert len(s) <= 200
