#!/usr/bin/env python3
"""Build a single NPU i8i32 (raw int32 accumulator) GEMM config/inst stream.
Usage: build_npu_one.py M K N k_tile m_chunk [tile_n]
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from iron.common.context import AIEContext
from iron_i8.op import GEMM

def main():
    M, K, N, kt, mc = (int(v) for v in sys.argv[1:6])
    tn = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    ctx = AIEContext()
    op = GEMM(M=M, K=K, N=N, tile_n=tn, k_tile=kt, m_chunk=mc,
              out_i32=True, context=ctx)
    op.compile()
    stem = op.name
    xcl = os.path.join(ctx.build_dir, op.config_name + ".xclbin")
    insts = [p for p in glob.glob(os.path.join(ctx.build_dir, "**", stem + ".bin"), recursive=True) if ".mlir.d" not in p]
    print(f"{op.config_name} {stem} {xcl} {insts}")

if __name__ == "__main__":
    main()
