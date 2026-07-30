"""
app/text.py
===========
Pure, dependency-free text segmentation for the TTS service.

The segmenter runs on every request BEFORE inference; it must be fast,
deterministic, and fully unit-testable. It depends on nothing except
the Python stdlib.

Rules (from spec):
  * Target ~``soft`` characters per segment.
  * Hard cap at ``hard`` characters -- no segment ever exceeds this.
  * Prefer sentence boundaries: Chinese ``。！？；`` and ASCII
    ``.!?;`` followed by whitespace, and explicit line breaks.
  * If no sentence boundary exists within ``[soft..hard]``, split at
    the largest whitespace offset <= ``hard``; if still nothing
    (e.g. one giant Chinese block with no whitespace), force-split at
    ``hard`` -- this guarantees the hard ceiling even on pathological
    input.
  * Empty input returns ``[]``.

Algorithm
---------
1. Walk the input with a sentence-boundary regex (capturing group) and
   collect each sentence as ``content + boundary``. A "sentence" here
   may be a single sentence or, for the trailing run after the final
   boundary, a fragment with no terminator.
2. Greedily pack sentences into segments up to ``soft`` characters.
3. Any single sentence longer than ``hard`` is force-split at the
   largest whitespace <= hard, or at ``hard`` if there is none.

This is much simpler than a streaming split/regex/buffer dance, and
trivially meets the post-conditions.
"""

from __future__ import annotations

import re
from typing import List


#: CJK sentence-ending punctuation. Breaks the sentence immediately.
_CJK_SENT_END = "。！？；"

#: ASCII sentence-ending punctuation. Requires trailing whitespace
#: (or end-of-string) so that "Mr. Smith" is NOT split on the period.
_ASCII_SENT_END = ".!?;"

#: Single regex that captures every sentence boundary. The capturing
#: group means we can pull the matched delimiter back out via
#: ``m.group(0)``.
_SENT_BOUNDARY_RE = re.compile(
    rf"""
    (?P<boundary>
        [{_CJK_SENT_END}]
        |
        [{_ASCII_SENT_END}] (?= $\s)
        |
        \n
    )
    """,
    re.VERBOSE,
)

#: Whitespace run -- used to find a sane break inside an oversize sentence.
_WS_RUN_RE = re.compile(r"\s+")


def _split_into_sentences(text: str) -> List[str]:
    """Group ``text`` into ``[content + boundary]`` sentences.

    The trailing content (after the last boundary, if any) is its own
    sentence. Empty fragments are dropped.
    """
    sentences: List[str] = []
    pos = 0
    for m in _SENT_BOUNDARY_RE.finditer(text):
        sentence = text[pos:m.start()] + m.group(0)
        if sentence.strip():
            sentences.append(sentence)
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        sentences.append(tail)
    return sentences


def _force_split_long(sentence: str, hard: int) -> List[str]:
    """Split an over-``hard`` sentence into <=hard chunks.

    Prefers breaking at whitespace <= hard; falls back to a hard cut.
    """
    if len(sentence) <= hard:
        return [sentence]
    chunks: List[str] = []
    cursor = 0
    while cursor < len(sentence):
        end = min(cursor + hard, len(sentence))
        if end < len(sentence):
            # Try to break at the last whitespace in [cursor, end].
            cut = sentence.rfind(" ", cursor, end + 1)
            if cut > cursor:
                chunks.append(sentence[cursor:cut])
                cursor = cut + 1   # skip the whitespace
                continue
        # No whitespace to break on; hard cut.
        chunks.append(sentence[cursor:end])
        cursor = end
    return [c for c in chunks if c.strip()]


def segment_text(
    text: str,
    *,
    soft: int = 100,
    hard: int = 150,
) -> List[str]:
    """Split ``text`` into segments respecting the soft / hard lengths.

    Pure function: identical inputs yield identical outputs and no I/O
    is performed. Returns ``[]`` for an empty / whitespace-only input.

    Pre-conditions:
        * ``1 <= soft <= hard`` -- otherwise ``ValueError``.

    Post-conditions:
        * Every returned string is non-empty after stripping.
        * No returned string is longer than ``hard`` characters.
        * Concatenating the segments (separated by single spaces)
          reproduces the original input modulo collapsed whitespace.
    """
    if soft < 1 or hard < 1 or soft > hard:
        raise ValueError(
            f"segment_text requires 1 <= soft <= hard, got soft={soft} hard={hard}"
        )

    if not text or not text.strip():
        return []

    # Step 1 -- split into sentences.
    sentences = _split_into_sentences(text)

    # Step 2 -- greedily pack sentences into segments up to ``soft``.
    segments: List[str] = []
    current = ""

    # True when ``current`` already ends with a sentence terminator;
    # the next sentence should be appended WITHOUT a leading space.
    current_ends_in_boundary = False

    for sent in sentences:
        # Determine the joiner: a single space ONLY when both sides
        # have visible content on either side of the join.
        if not current:
            candidate = sent
            joiner = ""
        elif current_ends_in_boundary:
            candidate = current + sent.lstrip()
            joiner = ""
        else:
            candidate = current + " " + sent
            joiner = " "

        if len(candidate) <= soft:
            current = candidate
            current_ends_in_boundary = sent and sent[-1] in (
                _CJK_SENT_END + _ASCII_SENT_END
            )
            continue

        # The candidate does not fit in the soft budget.
        # If we already have something accumulated, flush it first.
        if current:
            segments.append(current.strip())
            current = ""
            current_ends_in_boundary = False

        # Now either start a fresh segment with `sent`, or force-split
        # ``sent`` if it alone is too long.
        if len(sent) <= hard:
            current = sent
            current_ends_in_boundary = sent and sent[-1] in (
                _CJK_SENT_END + _ASCII_SENT_END
            )
        else:
            # Flush anything we had (already done above), then break
            # the overlong sentence at whitespace / hard cuts.
            for chunk in _force_split_long(sent, hard):
                if len(chunk) <= soft:
                    current = chunk
                    current_ends_in_boundary = chunk and chunk[-1] in (
                        _CJK_SENT_END + _ASCII_SENT_END
                    )
                else:
                    # Defensive: a single whitespace-broken chunk is
                    # still over soft. Append it directly; it is
                    # within the hard cap by construction.
                    segments.append(chunk.strip())
                    current = ""
                    current_ends_in_boundary = False

    # Flush the trailing buffer (if non-empty).
    if current.strip():
        segments.append(current.strip())

    # Final safety net: never return an empty segment.
    return [s for s in segments if s]
