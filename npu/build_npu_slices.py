#!/usr/bin/env python3
"""Build NPU i8i32 (raw int32 accumulator) instruction streams for the N-slice
shapes used by the dual-engine DiT (NPU takes the first N columns, iGPU the
rest and applies the per-channel scales in its consumer kernels).

Run from the repository root in an environment with IRON + the AIE toolchain:
  PYTHONPATH="$PWD/npu:$PYTHONPATH" python3 npu/build_npu_slices.py
Reuses the cached xclbin of each configuration; only new insts .bin files are
emitted into the AIEContext build directory (point H3_BUILD at it). The
emitted stream names carry the ``_i8i32`` suffix consumed by
``engine/crates/tandem-model/src/dual.rs`` (NPU_PREFIX).
"""
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from iron.common.context import AIEContext
from iron_i8.op import GEMM

# (tag, M, K, N_slice, k_tile, m_chunk)
# One xclbin config for all four projections (k_tile=768, m_chunk=1, M padded
# to 4352) so a single NPU hw_context serves qkv/out/fc1/fc2 without the
# ~2.3 ms/call xclbin context-switch penalty. out/fc2
# need K % 768 == 0, so their K is padded (7168->7680, 14336->15360) with
# zero-filled A (padded qx views) and B columns (pack_b_i8_ws_pad).
# N splits are balanced at the single-context concurrent rates.
SLICES = [
    ("qkv", 4352, 5376, 7168, 768, 1),
    ("fc1", 4352, 5376, 9472, 768, 1),
    ("fc2", 4352, 15360, 1536, 768, 1),
    ("out", 4352, 7680, 1408, 768, 1),
    # M=512 slices for `tandem dual-check` and 512^2 dual runs.
    ("qkv512", 512, 5376, 7168, 768, 1),
    ("fc1_512", 512, 5376, 9472, 768, 1),
    ("fc2_512", 512, 15360, 1536, 768, 1),
    ("out_512", 512, 7680, 1408, 768, 1),
    # M=1280 slices for 1024^2 dual runs (seq_len=1088 padded to 1280).
    ("qkv_1k", 1280, 5376, 7168, 768, 1),
    ("fc1_1k", 1280, 5376, 9472, 768, 1),
    ("fc2_1k", 1280, 15360, 1536, 768, 1),
    ("out_1k", 1280, 7680, 1408, 768, 1),
]


def main():
    ctx = AIEContext()
    for tag, M, K, N, kt, mc in SLICES:
        t0 = time.perf_counter()
        op = GEMM(M=M, K=K, N=N, tile_n=64, k_tile=kt, m_chunk=mc,
                  out_i32=True, context=ctx)
        op.compile()
        stem = op.name
        xcl = os.path.join(ctx.build_dir, op.config_name + ".xclbin")
        insts = glob.glob(os.path.join(ctx.build_dir, "**", stem + ".bin"), recursive=True)
        print(
            f"[{tag}] M={M} K={K} N={N} kt={kt} mc={mc} ma={op.tile_ma} "
            f"compile={time.perf_counter() - t0:.1f}s xclbin={xcl} insts={insts}",
            flush=True,
        )


if __name__ == "__main__":
    main()
