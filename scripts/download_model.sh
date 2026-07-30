#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/download_model.sh
# Idempotently download + verify + extract the kokoro-int8-multi-lang-v1_1
# sherpa-onnx TTS model.
#
# Behavior contract:
#   * Reads MODEL_URL (default: official sherpa-onnx release URL) and
#     MODEL_DIR (default: ./models/kokoro-int8-multi-lang-v1_1).
#   * If MODEL_DIR already contains every required file AND a
#     `.model.sha256` manifest exists, the manifest is verified against
#     the on-disk files. On full agreement we exit 0 immediately.
#   * If the manifest exists but verification fails, the directory is
#     wiped and re-downloaded.
#   * If the manifest is missing but all required files are present, we
#     regenerate the manifest from the current on-disk contents and
#     exit 0.
#   * Otherwise downloads the tarball to a .partial file then atomically
#     renames it to the final tarball path.
#   * Self-computes the tarball's SHA-256 and stores it in
#     <tarball>.sha256. We do NOT claim an official upstream checksum --
#     the file we write is purely our own local audit trail.
#   * After extraction, strictly verifies that every required file is
#     present. If anything is missing, the staging directory is wiped
#     and the script exits non-zero.
#   * The Kokoro int8 release ships a REAL model.int8.onnx (no Git LFS
#     pointer stub), so there is no Hugging Face fallback fetch. We only
#     sanity-check the file size: if it is suspiciously small the model
#     is treated as unavailable and the script exits non-zero.
#   * Persists a `.model.sha256` manifest under MODEL_DIR and a
#     `.int8_status` indicator ("ok" / "unavailable").
# ---------------------------------------------------------------------------
set -euo pipefail

URL="${MODEL_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_1.tar.bz2}"
TARGET_DIR="${MODEL_DIR:-./models/kokoro-int8-multi-lang-v1_1}"
MANIFEST="$TARGET_DIR/.model.sha256"
INT8_STATUS_FILE="$TARGET_DIR/.int8_status"

# Minimum size we treat as "real model, not stub". A genuine LFS pointer
# is 100-300 bytes; the real Kokoro int8 model.int8.onnx is ~89 MiB.
# 50 MiB is generous but well clear of any realistic stub.
INT8_MIN_SIZE="${INT8_MIN_SIZE:-52428800}"  # 50 MiB

# Required files (relative to TARGET_DIR) for Kokoro int8 multi-lang v1.1.
# The int8 tarball ships model.int8.onnx (real, no LFS pointer) plus the
# Kokoro auxiliary files. model.onnx (fp32) is NOT in this tarball; the
# fp32 variant lives in kokoro-multi-lang-v1_1.tar.bz2 if ever needed.
REQUIRED_FILES=(
  "model.int8.onnx"
  "voices.bin"
  "tokens.txt"
  "lexicon-zh.txt"
  "lexicon-us-en.txt"
  "phone-zh.fst"
  "date-zh.fst"
  "number-zh.fst"
  "espeak-ng-data"
  "dict"
)

log() { printf '[download_model] %s\n' "$*"; }
die() { printf '[download_model] ERROR: %s\n' "$*" >&2; exit 1; }

# Portable stat-bytes: Linux uses -c %s, macOS uses -f %z.
file_size() {
  stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || echo 0
}

# Returns 0 (true) if $1 looks like a Git LFS pointer stub. Although the
# Kokoro int8 release does not ship one, we keep this guard so a future
# upstream change that re-introduces a pointer is caught early.
is_lfs_pointer() {
  local f="$1"
  local sz
  sz=$(file_size "$f")
  if [[ "${sz:-0}" -gt 4096 ]]; then
    return 1
  fi
  head -c 256 "$f" 2>/dev/null | grep -q "git-lfs.github.com/spec"
}

# Returns 0 only if every entry of REQUIRED_FILES exists under $1.
all_required_files_present() {
  local root="$1"
  local f
  for f in "${REQUIRED_FILES[@]}"; do
    [[ -e "$root/$f" ]] || return 1
  done
  return 0
}

# Print sha256sum lines for every required entry under $1 to stdout.
# Works for both regular files and the dict/ / espeak-ng-data/ directories.
compute_manifest() {
  local root="$1"
  (
    cd "$root"
    local f
    for f in "${REQUIRED_FILES[@]}"; do
      if [[ -d "$f" ]]; then
        # NUL separators + sort so directory traversal is byte-deterministic.
        find "$f" -type f -print0 \
          | LC_ALL=C sort -z \
          | xargs -0 sha256sum
      else
        sha256sum "$f"
      fi
    done
  )
}

# ---------------------------------------------------------------------------
# 1) Idempotency check.
#    If MODEL_DIR is already complete:
#      * If .model.sha256 exists, verify every required file against it.
#        If verification passes, exit 0. If it fails, wipe + re-download.
#      * If .model.sha256 is missing, regenerate it from the current
#        on-disk contents and exit 0. We cannot prove correctness without
#        a reference, but we DO clearly (re)record the manifest so the
#        NEXT run can verify it.
#    If anything is incomplete, wipe and re-download.
# ---------------------------------------------------------------------------
if [[ -d "$TARGET_DIR" ]]; then
  if all_required_files_present "$TARGET_DIR"; then
    int8_ready=0
    int8_size=$(file_size "$TARGET_DIR/model.int8.onnx")
    if ! is_lfs_pointer "$TARGET_DIR/model.int8.onnx" \
        && [[ "$int8_size" -ge "$INT8_MIN_SIZE" ]] \
        && [[ -f "$INT8_STATUS_FILE" ]] \
        && [[ "$(tr -d '[:space:]' < "$INT8_STATUS_FILE")" == "ok" ]]; then
      int8_ready=1
    fi

    if [[ -f "$MANIFEST" ]]; then
      log "Verifying $MANIFEST against $TARGET_DIR ..."
      if compute_manifest "$TARGET_DIR" > "$MANIFEST.recompute.$$" 2>/dev/null; then
        if diff -q "$MANIFEST" "$MANIFEST.recompute.$$" >/dev/null && [[ $int8_ready -eq 1 ]]; then
          rm -f "$MANIFEST.recompute.$$"
          log "$TARGET_DIR verified against $MANIFEST (${#REQUIRED_FILES[@]} entries). Skipping download."
          exit 0
        fi
        rm -f "$MANIFEST.recompute.$$"
      else
        log "Failed to recompute hashes under $TARGET_DIR; will re-download."
        rm -f "$MANIFEST.recompute.$$"
      fi
      if [[ $int8_ready -ne 1 ]]; then
        log "Existing INT8 model is unavailable, invalid, or still an LFS pointer; rebuilding model directory to retry."
      else
        log "$MANIFEST does not match current contents of $TARGET_DIR."
      fi
      log "Wiping $TARGET_DIR for a clean re-download."
      rm -rf "$TARGET_DIR"
    elif [[ $int8_ready -eq 1 ]]; then
      log "$TARGET_DIR is complete but $MANIFEST is missing; regenerating manifest."
      compute_manifest "$TARGET_DIR" > "$MANIFEST"
      log "Wrote $(wc -l < "$MANIFEST") hash lines to $MANIFEST"
      log "Done. Model installed at: $TARGET_DIR"
      exit 0
    else
      log "Existing INT8 model is unavailable, invalid, or still an LFS pointer; rebuilding model directory to retry."
      rm -rf "$TARGET_DIR"
    fi
  else
    log "Existing $TARGET_DIR is incomplete; will re-download."
    rm -rf "$TARGET_DIR"
  fi
fi

# Ensure parent dir exists; if it does not, create it.
PARENT_DIR="$(dirname -- "$TARGET_DIR")"
if [[ ! -d "$PARENT_DIR" ]]; then
  log "Creating parent directory $PARENT_DIR"
  mkdir -p "$PARENT_DIR"
fi

TARBALL="$TARGET_DIR.tar.bz2"
TARBALL_PARTIAL="$TARBALL.partial"
SHA_FILE="$TARBALL.sha256"

# ---------------------------------------------------------------------------
# 2) Validate any pre-existing tarball against the saved SHA-256.
# ---------------------------------------------------------------------------
verify_tarball() {
  local actual expected
  expected="$(awk 'NF{print $1; exit}' "$SHA_FILE" || true)"
  if [[ -z "$expected" ]]; then
    log "Saved sha256 file is empty: $SHA_FILE"
    return 1
  fi
  actual="$(sha256sum "$TARBALL" | awk 'NF{print $1}')"
  if [[ "$expected" != "$actual" ]]; then
    log "sha256 mismatch for $TARBALL"
    log "  expected: $expected"
    log "  actual:   $actual"
    return 1
  fi
  log "sha256 verified for $TARBALL"
  return 0
}

if [[ -f "$TARBALL" ]]; then
  log "Found existing tarball: $TARBALL"
  if [[ -f "$SHA_FILE" ]]; then
    if ! verify_tarball; then
      log "Removing invalid tarball, will re-download."
      rm -f "$TARBALL" "$SHA_FILE"
    fi
  else
    log "No sha256 file alongside tarball; will re-download to record one."
    rm -f "$TARBALL"
  fi
fi

# ---------------------------------------------------------------------------
# 3) Download (if needed) into a .partial file, then atomic-rename.
# ---------------------------------------------------------------------------
if [[ ! -f "$TARBALL" ]]; then
  log "Downloading:"
  log "  url:     $URL"
  log "  target:  $TARBALL_PARTIAL"
  # -f fail on HTTP errors, -L follow redirects, --retry for transient errors.
  if ! curl -fL --retry 3 --retry-delay 2 --connect-timeout 30 \
        -o "$TARBALL_PARTIAL" "$URL"; then
    rm -f "$TARBALL_PARTIAL"
    die "download failed: $URL"
  fi
  # Atomic rename (same filesystem).
  mv "$TARBALL_PARTIAL" "$TARBALL"
  log "Download complete: $(du -h -- "$TARBALL" | awk '{print $1}')"
fi

# ---------------------------------------------------------------------------
# 4) Self-compute and persist the tarball's SHA-256. (No official checksum
#    is claimed; this is purely our own audit trail.)
# ---------------------------------------------------------------------------
log "Computing sha256 of $TARBALL"
sha256sum "$TARBALL" | awk -v f="$(basename -- "$TARBALL")" '{print $1"  "f}' > "$SHA_FILE"
log "Saved sha256 to $SHA_FILE"

# ---------------------------------------------------------------------------
# 5) Extract to a staging directory and verify required files.
# ---------------------------------------------------------------------------
STAGE_DIR="${TARGET_DIR}.extract.$$"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

log "Extracting $TARBALL -> $STAGE_DIR"
if ! tar -xjf "$TARBALL" -C "$STAGE_DIR"; then
  rm -rf "$STAGE_DIR"
  die "tar extract failed for $TARBALL"
fi

# The upstream tarball may unpack into a single subdirectory. Detect it.
EXTRACTED_ROOT="$STAGE_DIR"
if [[ -d "$STAGE_DIR/kokoro-int8-multi-lang-v1_1" ]]; then
  EXTRACTED_ROOT="$STAGE_DIR/kokoro-int8-multi-lang-v1_1"
fi

# Strict verification: every required file/dir must be present.
missing_list=()
for f in "${REQUIRED_FILES[@]}"; do
  if [[ ! -e "$EXTRACTED_ROOT/$f" ]]; then
    missing_list+=("$f")
  fi
done
if (( ${#missing_list[@]} > 0 )); then
  rm -rf "$STAGE_DIR"
  die "required file(s) missing after extraction: ${missing_list[*]}"
fi

# Atomic-ish move into place.
rm -rf "$TARGET_DIR"
mv "$EXTRACTED_ROOT" "$TARGET_DIR"
rm -rf "$STAGE_DIR"

# ---------------------------------------------------------------------------
# 6) INT8 sanity: the Kokoro int8 tarball ships a REAL model.int8.onnx,
#    so no LFS replacement is needed. We only confirm it is not a
#    suspiciously small stub (or an unexpected LFS pointer).
# ---------------------------------------------------------------------------
INT8_PATH="$TARGET_DIR/model.int8.onnx"
INT8_STATUS="ok"

if [[ -f "$INT8_PATH" ]]; then
  sz=$(file_size "$INT8_PATH")
  if is_lfs_pointer "$INT8_PATH"; then
    log "ERROR: model.int8.onnx is a Git LFS pointer (unexpected for Kokoro int8)."
    INT8_STATUS="unavailable"
  elif [[ "${sz:-0}" -lt "$INT8_MIN_SIZE" ]]; then
    log "WARNING: model.int8.onnx is only ${sz} bytes -- treating as unavailable."
    INT8_STATUS="unavailable"
  fi
else
  log "ERROR: model.int8.onnx is missing after extraction."
  INT8_STATUS="unavailable"
fi

# Write the status file so the benchmark (and humans) can see it at a
# glance without re-deriving the answer from the file size.
echo "$INT8_STATUS" > "$INT8_STATUS_FILE"
log "INT8 status: $INT8_STATUS (recorded at $INT8_STATUS_FILE)"

# ---------------------------------------------------------------------------
# 7) Persist a per-file manifest. Done AFTER any fix-up so the manifest
#    reflects the final on-disk state.
# ---------------------------------------------------------------------------
log "Computing per-file manifest under $MANIFEST"
compute_manifest "$TARGET_DIR" > "$MANIFEST"
log "Wrote $(wc -l < "$MANIFEST") hash lines to $MANIFEST"

# ---------------------------------------------------------------------------
# 8) Final reporting and exit code.
#    The Kokoro int8 model is the only variant in this tarball, and it is
#    always present and valid when the download succeeds, so a non-ok
#    status here means the download/extract itself failed.
# ---------------------------------------------------------------------------
if [[ "$INT8_STATUS" == "ok" ]]; then
  log "Done. Model installed at: $TARGET_DIR"
  exit 0
fi

log ""
log "================================================================="
log "Model installation INCOMPLETE: INT8 UNAVAILABLE."
log ""
log "Reason:"
log "  model.int8.onnx is missing, an LFS pointer, or truncated."
log ""
log "Effect:"
log "  - The TTS service (which defaults to VARIANT=int8) WILL FAIL."
log "  - Re-run this script once network access is available to retry."
log "================================================================="
exit 1
