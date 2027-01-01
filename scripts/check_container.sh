#!/usr/bin/env bash
# Check that the service fits the free host: 512 MB, 0.1 CPU, one 24-megapixel photo.
set -euo pipefail
cd "$(dirname "$0")/.."

limit=400000000
image=disaster-damage-triage
name=$image-check-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT

docker build -t "$image" .
docker run -d --name "$name" --memory=512m --memory-swap=512m --cpus=0.1 \
  -p 127.0.0.1::8000 "$image" >/dev/null
url=http://$(docker port "$name" 8000)

for _ in $(seq 120); do
  curl -fsS "$url/health" >/dev/null 2>&1 && ready=1 && break
  sleep 1
done
if [ -z "${ready:-}" ]; then
  echo "FAIL: /health did not answer" >&2
  docker logs "$name" >&2
  exit 1
fi

# Made in a second container, so this computer needs only Docker and curl.
if ! docker run --rm "$image" python -c '
import sys
from PIL import Image
photo = Image.effect_noise((6000, 4000), 30).convert("RGB")
photo.save(sys.stdout.buffer, "JPEG", quality=75)
' | curl -sS --fail-with-body --max-time 120 -F "file=@-;filename=photo.jpg" "$url/predict"; then
  echo "FAIL: /predict did not answer" >&2
  docker logs "$name" >&2
  exit 1
fi
echo

# cgroup v2, then v1. The peak also counts files the kernel has cached.
peak=$(docker exec "$name" sh -c 'cat /sys/fs/cgroup/memory.peak 2>/dev/null ||
  cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes')
echo "Peak memory: $((peak / 1000000)) MB (limit $((limit / 1000000)) MB)"
if [ "$peak" -ge "$limit" ]; then
  echo "FAIL: too much memory" >&2
  exit 1
fi
echo PASS
