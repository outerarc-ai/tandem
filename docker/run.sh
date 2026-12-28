#!/usr/bin/env bash
# Example container launcher. Adjust IMAGE, MODEL_DIR, XRT paths.
set -euo pipefail
IMAGE="${IMAGE:-rocm/sgl-dev:v0.5.21-rocm724-gfx1151-20261008}"  # override with any ROCm 7.x image
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
MODEL_DIR="${MODEL_DIR:-/path/to/models}"

args=(--rm -it --device /dev/kfd --device /dev/dri --ipc=host --ulimit memlock=-1
      -v "$REPO_DIR":/workspace/tandem -v "$MODEL_DIR":/models -w /workspace/tandem)
if [ -e /dev/accel/accel0 ]; then
  args+=(--device /dev/accel/accel0)
fi
exec docker run "${args[@]}" "$IMAGE" bash
