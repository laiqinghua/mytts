#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/download_model.sh
# Idempotently download + verify + extract the vits-melo-tts-zh_en model.
#
# Behavior contract:
#   * Reads MODEL_URL (default: official sherpa-onnx release URL) and
#     MODEL_DIR (default: ./models/vits-melo-tts-zh_en).
#   * If MODEL_DIR already contains every required file AND a
#     `.model.sha256` manifest exists, the manifest is verified against
#     the on-disk files. On full agreement we exit 0 immediately.
#   * If the manifest exists but verification fails (any file changed),
#     the directory is wiped and re-downloaded.
#   * If the manifest is missing but all required files are present, we
#     regenerate the manifest from the current on-disk contents and
#     exit 0 (the files are presumed good; we have no reference to
#     compare against).
#   * Otherwise downloads the tarball to a .partial file then atomically
#     renames it to the final tarball path.
#   * Self-computes the tarball's SHA-256 and stores it in
#     <tarball>.sha256. We do NOT pretend an official upstream checksum
#     exists -- the file we write is purely our own local audit trail.
#   * If a previous tarball exists alongside a .sha256 file, the existing
#     tarball is validated; on mismatch it is removed and re-downloaded.
#   * After extraction into a staging directory, the script strictly verifies
#     that every required file is present. If anything is missing, the
#     staging directory is wiped and the script exits non-zero.
#   * Detects the Git LFS pointer stub that the official tarball ships
#     as `model.int8.onnx` (a ~133-byte text file) and replaces it with
#     the real ONNX from Hugging Face, verified against the OID
#     declared in the pointer itself. If the HF fetch fails, INT8 is
#     marked unavailable (status file + non-zero exit) but the model
#     directory remains in place so FP32 benchmarks still work.
#   * Persists a `.model.sha256` manifest under MODEL_DIR (recomputed
#     after any INT8 fix-up) and a `.int8_status` indicator that
#     records whether the INT8 model is real or still a pointer.
# ---------------------------------------------------------------------------
set -euo pipefail

URL="${MODEL_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2}"
TARGET_DIR="${MODEL_DIR:-./models/vits-melo-tts-zh_en}"
MANIFEST="$TARGET_DIR/.model.sha256"
INT8_STATUS_FILE="$TARGET_DIR/.int8_status"

# Real INT8 model is fetched from Hugging Face because the official
# release tarball only carries a Git LFS pointer stub. The SHA-256
# below is the OID declared by that pointer, so it is the de-facto
# upstream checksum for the LFS-tracked blob.
HF_INT8_URL="${HF_INT8_URL:-https://huggingface.co/csukuangfj/vits-melo-tts-zh_en/resolve/main/model.int8.onnx?download=true}"
INT8_EXPECTED_SHA="${INT8_EXPECTED_SHA:-f085f5079e05f039b800aeb542f5253c26a303211b0c6465d0d9387977855a63}"
INT8_EXPECTED_SIZE="${INT8_EXPECTED_SIZE:-53517430}"
# Minimum size we treat as "real model, not stub". A genuine LFS
# pointer is 100-300 bytes; the real INT8 model is ~51 MiB. 10 MiB
# is generous but well clear of any realistic stub.
INT8_MIN_SIZE="${INT8_MIN_SIZE:-10485760}"  # 10 MiB

# Required files (relative to TARGET_DIR). Both variants share the same
# auxiliary files (lexicon, tokens, FSTs, dict/).
REQUIRED_FILES=(
  "model.onnx"
  "model.int8.onnx"
  "tokens.txt"
  "lexicon.txt"
  "phone.fst"
  "date.fst"
  "number.fst"
  "new_heteronym.fst"
  "dict"
)

log() { printf '[download_model] %s\n' "$*"; }
die() { printf '[download_model] ERROR: %s\n' "$*" >&2; exit 1; }

# Portable stat-bytes: Linux uses -c %s, macOS uses -f %z.
file_size() {
  stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || echo 0
}

# Returns 0 (true) if $1 looks like a Git LFS pointer stub. The
# official tarball ships model.int8.onnx as exactly such a stub: a
# ~133-byte text file beginning with the LFS spec URL.
is_lfs_pointer() {
  local f="$1"
  local sz
  sz=$(file_size "$f")
  # Real LFS pointers are 100-300 bytes; refuse to even read larger files.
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
# Works for both regular files and the dict/ directory.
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
        log "Existing INT8 model is unavailable, invalid, or still an LFS pointer; rebuilding model directory to retry the verified INT8 download."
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
      log "Existing INT8 model is unavailable, invalid, or still an LFS pointer; rebuilding model directory to retry the verified INT8 download."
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
if [[ -d "$STAGE_DIR/vits-melo-tts-zh_en" ]]; then
  EXTRACTED_ROOT="$STAGE_DIR/vits-melo-tts-zh_en"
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
# 6) Detect a Git LFS pointer stub in model.int8.onnx.
#
# The official release tarball ships the INT8 checkpoint as a ~133-byte
# text file (an LFS pointer that declares
#   oid sha256:f085f5079e05f039b800aeb542f5253c26a303211b0c6465d0d9387977855a63
#   size 53517430
# ). The real ONNX blob is NOT in the tarball. We attempt to fetch the
# real file from Hugging Face and replace the pointer atomically.
#
# If the HF fetch fails (no network, rate limit, etc.) we restore the
# pointer so the directory is left in a complete, predictable state and
# set INT8_STATUS="unavailable". The script then exits 1 so the
# operator sees the gap clearly. FP32 benchmarks still work in this
# state; INT8 benchmarks will fail with a clear error from the
# check_model_files LFS / size check.
# ---------------------------------------------------------------------------
INT8_PATH="$TARGET_DIR/model.int8.onnx"
INT8_STATUS="ok"

if [[ -f "$INT8_PATH" ]] && is_lfs_pointer "$INT8_PATH"; then
  log "model.int8.onnx is a Git LFS pointer (small stub), not the real model."
  log "Attempting to download the real file from Hugging Face:"
  log "  url:      $HF_INT8_URL"
  log "  expected: sha256=$INT8_EXPECTED_SHA (size ~$INT8_EXPECTED_SIZE bytes)"

  HF_PARTIAL="$INT8_PATH.hf.partial"
  LFS_BACKUP="$INT8_PATH.lfs_pointer"

  # Move the pointer aside so we can replace it atomically. If anything
  # downstream fails we move the pointer back so the directory is
  # never left in a half-baked state.
  mv "$INT8_PATH" "$LFS_BACKUP"

  if curl -fL --retry 3 --retry-delay 2 --connect-timeout 30 \
        -o "$HF_PARTIAL" "$HF_INT8_URL" 2>/dev/null; then
    actual=$(sha256sum "$HF_PARTIAL" | awk '{print $1}')
    if [[ "$actual" == "$INT8_EXPECTED_SHA" ]]; then
      log "Downloaded real model.int8.onnx; SHA-256 matches the OID from the LFS pointer."
      mv "$HF_PARTIAL" "$INT8_PATH"
      rm -f "$LFS_BACKUP"
    else
      log "ERROR: SHA-256 mismatch for the downloaded file."
      log "  expected: $INT8_EXPECTED_SHA"
      log "  actual:   $actual"
      rm -f "$HF_PARTIAL"
      mv "$LFS_BACKUP" "$INT8_PATH"  # restore the pointer
      INT8_STATUS="unavailable"
    fi
  else
    log "ERROR: Hugging Face download failed (network / auth / rate limit)."
    rm -f "$HF_PARTIAL"
    mv "$LFS_BACKUP" "$INT8_PATH"  # restore the pointer
    INT8_STATUS="unavailable"
  fi
fi

# Final size sanity: if model.int8.onnx is still suspiciously small
# (e.g. the LFS replacement was attempted but somehow still tiny),
# mark it unavailable rather than letting the benchmark fail later
# with a confusing error.
if [[ -f "$INT8_PATH" ]]; then
  sz=$(file_size "$INT8_PATH")
  if [[ "${sz:-0}" -lt "$INT8_MIN_SIZE" ]]; then
    log "WARNING: model.int8.onnx is only ${sz} bytes -- treating as unavailable."
    INT8_STATUS="unavailable"
  fi
fi

# Write the status file so the benchmark (and humans) can see it at
# a glance without re-deriving the answer from the file size.
echo "$INT8_STATUS" > "$INT8_STATUS_FILE"
log "INT8 status: $INT8_STATUS (recorded at $INT8_STATUS_FILE)"

# ---------------------------------------------------------------------------
# 7) Persist a per-file manifest. Done AFTER any INT8 fix-up so the
#    manifest reflects the final on-disk state. (The tarball's LFS
#    pointer hashes would otherwise be recorded as the "correct"
#    contents, which is wrong.)
# ---------------------------------------------------------------------------
log "Computing per-file manifest under $MANIFEST"
compute_manifest "$TARGET_DIR" > "$MANIFEST"
log "Wrote $(wc -l < "$MANIFEST") hash lines to $MANIFEST"

# ---------------------------------------------------------------------------
# 8) Final reporting and exit code.
#    FP32 is always present and valid (the tarball ships the real
#    model.onnx). INT8 may be unavailable if the HF fetch failed; we
#    exit non-zero in that case so the operator sees the gap
#    immediately, even though the model dir is on disk and FP32 will
#    work.
# ---------------------------------------------------------------------------
if [[ "$INT8_STATUS" == "ok" ]]; then
  log "Done. Model installed at: $TARGET_DIR"
  exit 0
fi

log ""
log "================================================================="
log "Model installation INCOMPLETE: FP32 OK, INT8 UNAVAILABLE."
log ""
log "Reason:"
log "  The official tarball ships model.int8.onnx as a 133-byte Git"
log "  LFS pointer. The real blob could not be fetched from Hugging"
log "  Face. See the lines above for the curl / sha256sum output."
log ""
log "Effect:"
log "  - FP32 benchmarks (--variant fp32) WILL WORK."
log "  - INT8 benchmarks (--variant int8) WILL FAIL with a clear"
log "    error from the model's own LFS-pointer / size check."
log ""
log "To retry, re-run this script once network / Hugging Face access"
log "is available, or set VARIANT=fp32 in the benchmark run to skip"
log "INT8 entirely."
log "================================================================="
exit 1
