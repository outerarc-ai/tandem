#!/usr/bin/env bash
# Build the native C++/HIP bridges (gfx1151 + XRT).
# Requires: ROCm hipcc, XRT headers/libs (xrt_coreutil, xrt_core).
set -euo pipefail

ENG="${H3_ENGINE:-$(cd "$(dirname "$0")/.." && pwd)}"
XRT="${XRT_DIR:-${H3_XRT_DIR:-/opt/xilinx/xrt}}"
ROCM="${ROCM_DIR:-/opt/rocm}"
NATIVE="${H3_NATIVE_DIR:-$ENG/native}"
mkdir -p "$NATIVE"

# NPU XRT C ABI bridge (uses a minimal uuid stub when uuid-dev is absent).
"$ROCM/bin/hipcc" -shared -fPIC -O2 -std=c++17 --offload-arch=gfx1151 \
  -I"$ENG/csrc/stub_include" -I"$XRT/include" \
  "$ENG/csrc/npu_bridge.cpp" \
  -L"$XRT/lib" -lxrt_coreutil -lxrt_core -Wl,-rpath,"$XRT/lib" \
  -o "$NATIVE/libtandem_npu_bridge.so"

# iGPU HIP kernels (rotate+quantize, rocWMMA int8 GEMM, attention, DiT/VAE ops).
"$ROCM/bin/hipcc" -shared -fPIC -O2 -std=c++17 --offload-arch=gfx1151 \
  -I"$ROCM/include" "$ENG/csrc/igpu_kernels.hip" \
  -o "$NATIVE/libtandem_igpu_bridge.so"

# Qwen3.5 W8A8 engine kernels (dense int8 WMMA/GEMV, grouped MoE, GDN, attention).
"$ROCM/bin/hipcc" -O2 -std=c++17 -fPIC -shared --offload-arch=gfx1151 \
  -I"$ROCM/include" -I"$ENG/csrc" "$ENG/csrc/qwen35_engine.hip" \
  -L"$NATIVE" -ltandem_npu_bridge -Wl,-rpath,"$NATIVE:$XRT/lib" \
  -o "$NATIVE/libtandem_qwen35.so"

echo "built: $NATIVE/libtandem_npu_bridge.so $NATIVE/libtandem_igpu_bridge.so $NATIVE/libtandem_qwen35.so"
