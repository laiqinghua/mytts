"""
app/voices.py
=============
Canonical Kokoro voice-name -> speaker-id (``sid``) mapping for the
``kokoro-int8-multi-lang-v1_1`` model.

Kokoro's ``voices.bin`` is built by concatenating speaker embeddings in
the order of the upstream ``kokoro`` package's ``VOICES`` tuple. The
first 50 entries are the well-known *named* voices (cross-language); the
multilingual v1.1 build then appends further multilingual embeddings, so
the file actually contains **103 speakers (sid 0..102)**. Only sid 0..49
carry a stable published name here; sid 50..102 are multilingual
embeddings that are selectable by integer index only.

IMPORTANT CONTRACT
-------------------
* The integer ``sid`` is ALWAYS authoritative. If a future model build
  reorders ``voices.bin``, the name->sid table below may be off, but
  integer selection still works against the real embeddings.
* To discover the *live* mapping for a specific checkout, run the
  upstream ``kokoro`` package's ``VOICES`` tuple, or
  ``speech kokoro --list-voices``, against that exact model directory.
* For the legacy VITS (Melo zh_en) backend, only ``sid=0`` exists; any
  non-zero value is meaningless there and should not be requested.
"""

from __future__ import annotations

from typing import Dict

#: Highest valid speaker id for the Kokoro multi-lang v1.1 build
#: (103 speakers: sid 0..102).
KOKORO_SID_MAX = 102

#: Named voice -> sid, in the canonical Kokoro VOICES ordering.
#: (American/British English, Spanish, French, Hindi, Italian, Japanese,
#: Portuguese, and Mandarin Chinese female voices.)
VOICE_NAME_TO_SID: Dict[str, int] = {
    # American English (female)
    "af_alloy": 0,
    "af_aoede": 1,
    "af_bella": 2,
    "af_heart": 3,
    "af_jessica": 4,
    "af_kore": 5,
    "af_nicole": 6,
    "af_nova": 7,
    "af_river": 8,
    "af_sarah": 9,
    "af_sky": 10,
    # American English (male)
    "am_adam": 11,
    "am_echo": 12,
    "am_eric": 13,
    "am_fenrir": 14,
    "am_liam": 15,
    "am_michael": 16,
    "am_onyx": 17,
    "am_puck": 18,
    "am_santa": 19,
    # British English (female)
    "bf_alice": 20,
    "bf_emma": 21,
    "bf_isabella": 22,
    "bf_lily": 23,
    # British English (male)
    "bm_daniel": 24,
    "bm_fable": 25,
    "bm_george": 26,
    "bm_lewis": 27,
    # Spanish
    "ef_dora": 28,
    "em_alex": 29,
    "em_santa": 30,
    # French
    "ff_siwis": 31,
    # Hindi
    "hf_alpha": 32,
    "hf_beta": 33,
    "hm_omega": 34,
    "hm_psi": 35,
    # Italian
    "if_sara": 36,
    "im_nicola": 37,
    # Japanese
    "jf_alpha": 38,
    "jf_gongitsune": 39,
    "jf_nezumi": 40,
    "jf_tebukuro": 41,
    "jm_kumo": 42,
    # Portuguese (Brazil)
    "pf_dora": 43,
    "pm_alex": 44,
    "pm_santa": 45,
    # Chinese (Mandarin, female)
    "zf_xiaobei": 46,
    "zf_xiaoni": 47,
    "zf_xiaoxiao": 48,
    "zf_xiaoyi": 49,
}


def resolve_voice_sid(voice: str, *, default_sid: int = 0) -> int:
    """Resolve a ``voice`` request value to a speaker id.

    Resolution rules (first match wins):

    1. A bare integer string (e.g. ``"12"``, ``"31"``) is treated as a
       direct ``sid``.
    2. A known voice name (e.g. ``"af_heart"``, ``"zf_xiaoxiao"``) maps
       to its canonical ``sid``. Matching is case-insensitive.
    3. Anything unrecognised (including an empty/``None`` value) falls
       back to ``default_sid`` (the deployment default) so OpenAI
       clients sending an unknown voice string still get audio instead
       of a hard error.

    The returned value is NOT range-checked here; callers should clamp
    it to ``[0, KOKORO_SID_MAX]`` (or to ``0`` for the VITS backend)
    before handing it to the engine.
    """
    if voice is None:
        return int(default_sid)
    v = voice.strip()
    if v == "":
        return int(default_sid)
    # Bare integer -> direct sid.
    if v.lstrip("-").isdigit():
        return int(v)
    # Known name -> mapped sid.
    sid = VOICE_NAME_TO_SID.get(v.lower())
    if sid is not None:
        return sid
    return int(default_sid)
