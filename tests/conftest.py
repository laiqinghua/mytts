"""
tests/conftest.py
=================
Adds the scripts/ directory to sys.path so the unit tests can import
``benchmark_model`` without installing the project as a package.

Tests must remain runnable WITHOUT:
  * a real TTS model on disk,
  * sherpa-onnx installed,
  * ffmpeg installed.

If sherpa-onnx is missing, ``benchmark_model`` still imports cleanly
because that import is lazy (inside ``load_tts``).
"""

import sys
from pathlib import Path

# Resolve <repo>/scripts/ and prepend it to sys.path.
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
