#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/run_phase0.sh
# Container-internal driver for the Phase 0 benchmark suite.
#
# Runs (for each requested variant):
#   1. A short Chinese sentence.
#   2. A mixed Chinese-English sentence.
#   3. A longer stability sentence, with an iteration count drawn from
#      STABILITY_ITERATIONS (default 5) so it can be bumped for soak runs.
#
# Outputs land under $REPORTS_DIR (default /reports):
#   * One JSON report per (variant, text) combination.
#   * The MP3 artefacts referenced from each report.
#
# Environment variables (all optional):
#   REPORTS_DIR            default /reports
#   MODEL_DIR              default /models/kokoro-int8-multi-lang-v1_1
#   THREADS                default 2
#   BITRATE                default 64k
#   WARMUP                 default 1
#   ITERATIONS             default 3   (used for short/mixed runs)
#   STABILITY_ITERATIONS   default 5   (used for the long stability run)
#   WARMUP_STABILITY       default 2   (more warmup for the longer text)
#   VARIANT                default "fp32 int8" (space-separated)
#   FAIL_FAST              default 1   (stop on first error)
# ---------------------------------------------------------------------------
set -euo pipefail

REPORTS_DIR="${REPORTS_DIR:-/reports}"
MODEL_DIR="${MODEL_DIR:-/models/kokoro-int8-multi-lang-v1_1}"
THREADS="${THREADS:-2}"
BITRATE="${BITRATE:-64k}"
WARMUP="${WARMUP:-1}"
ITERATIONS="${ITERATIONS:-3}"
STABILITY_ITERATIONS="${STABILITY_ITERATIONS:-5}"
WARMUP_STABILITY="${WARMUP_STABILITY:-2}"
VARIANT="${VARIANT:-int8}"
FAIL_FAST="${FAIL_FAST:-1}"
SCRIPT="/app/scripts/benchmark_model.py"

mkdir -p "$REPORTS_DIR"

if [[ ! -x "$SCRIPT" ]]; then
  echo "[run_phase0] benchmark script not found or not executable: $SCRIPT" >&2
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "[run_phase0] model directory not found: $MODEL_DIR" >&2
  echo "[run_phase0] Run scripts/download_model.sh on the host and bind-mount the result." >&2
  exit 1
fi

# Detect early if the bind-mounted reports directory is not writable by
# this user. This catches the common "host reports/ is owned by root"
# case (mode 0755, owner root) BEFORE we burn a model load on a run
# that would later fail to write its report.
#
# The host-side fix is:
#   sudo chown -R "$(id -u)":"$(id -g)" reports/
# or, equivalently, run docker compose with HOST_UID/HOST_GID set to
# the owner of reports/.
if [[ ! -d "$REPORTS_DIR" ]]; then
  echo "[run_phase0] reports directory does not exist: $REPORTS_DIR" >&2
  echo "[run_phase0] current user inside container: $(id)" >&2
  echo "[run_phase0] fix on the host: 'sudo chown -R \$(id -u):\$(id -g) reports/'" >&2
  exit 1
fi
if [[ ! -w "$REPORTS_DIR" ]]; then
  echo "[run_phase0] reports directory is NOT writable: $REPORTS_DIR" >&2
  echo "[run_phase0] current user inside container: $(id)" >&2
  echo "[run_phase0] ls -ld: $(ls -ld "$REPORTS_DIR" 2>/dev/null || echo '(cannot stat)')" >&2
  echo "[run_phase0] fix on the host (do NOT chmod 777):" >&2
  echo "[run_phase0]   sudo chown -R \"\$(id -u)\":\"\$(id -g)\" reports/" >&2
  echo "[run_phase0]   (or set HOST_UID/HOST_GID to the owner of reports/ on the host)" >&2
  exit 1
fi

# ---- Text corpus ----------------------------------------------------------
SHORT_ZH_TEXT="今天天气很好，我们一起去公园散步吧。"
MIXED_ZH_EN_TEXT="今天的 conference 很成功，next step 是 deployment。"
# A longer, more phonetically diverse paragraph to exercise stability.
STABILITY_TEXT="在人工智能领域，深度学习已经取得了显著的进展。今天我们来讨论一下自然语言处理的最新趋势，以及大语言模型在各个行业中的应用前景。"

# ---- Run helpers ----------------------------------------------------------
run_one() {
  local variant="$1" name="$2" text="$3" iters="$4" warm="$5" report_name="$6"
  echo "=========================================================="
  echo "[run_phase0] variant=${variant}  name=${name}  iters=${iters}  warmup=${warm}"
  echo "[run_phase0] text: ${text}"
  echo "----------------------------------------------------------"
  if ! python "$SCRIPT" \
        --model-dir "$MODEL_DIR" \
        --variant "$variant" \
        --threads "$THREADS" \
        --iterations "$iters" \
        --warmup "$warm" \
        --text "$text" \
        --output-dir "$REPORTS_DIR" \
        --bitrate "$BITRATE" \
        --report-name "$report_name"; then
    echo "[run_phase0] FAILED: variant=${variant} name=${name}" >&2
    if [[ "$FAIL_FAST" == "1" ]]; then
      exit 1
    fi
  fi
}

# ---- Main loop ------------------------------------------------------------
for v in $VARIANT; do
  case "$v" in
    fp32|int8) ;;
    *) echo "[run_phase0] unknown VARIANT token: $v (expected fp32 or int8)" >&2; exit 1;;
  esac
  run_one "$v" "short_zh"        "$SHORT_ZH_TEXT"        "$ITERATIONS"           "$WARMUP"            "phase0_${v}_short_zh.json"
  run_one "$v" "mixed_zh_en"     "$MIXED_ZH_EN_TEXT"     "$ITERATIONS"           "$WARMUP"            "phase0_${v}_mixed_zh_en.json"
  run_one "$v" "stability_long"  "$STABILITY_TEXT"       "$STABILITY_ITERATIONS" "$WARMUP_STABILITY"  "phase0_${v}_stability_long.json"
done

echo "=========================================================="
echo "[run_phase0] all runs complete. Reports in: $REPORTS_DIR"
ls -1 "$REPORTS_DIR"
