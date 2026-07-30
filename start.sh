#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[start] project dir: $SCRIPT_DIR"

command -v docker >/dev/null || { echo "[start] docker not found"; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "[start] docker compose plugin not found"; exit 1; }

mkdir -p reports /tmp/mytts-tts
chown -R "$(id -u)":"$(id -g)" reports /tmp/mytts-tts

echo "[start] ensuring model is present..."
./scripts/download_model.sh

if docker ps -a --format '{{.Names}}' | grep -qx 'mytts-tts'; then
  echo "[start] removing stale container 'mytts-tts'..."
  docker rm -f mytts-tts >/dev/null
fi

echo "[start] docker compose build tts..."
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose build tts

echo "[start] docker compose up -d tts..."
echo "[start] no CPU cap; sherpa_onnx uses THREADS=${THREADS:-2}"
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose up -d tts

echo "[start] waiting for /ready ..."
for i in $(seq 1 30); do
  code=$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/ready 2>/dev/null || true)
  if [ "$code" = "200" ]; then
    echo "[start] ready after $((i*2))s"
    curl -sS http://127.0.0.1:8000/ready
    echo ""
    echo "[start] done. tail logs with: docker compose logs -f tts"
    exit 0
  fi
  sleep 2
done

echo "[start] service did not become ready within 60s"
echo "[start] tail of logs:"
docker compose logs --tail 30 tts || true
exit 1