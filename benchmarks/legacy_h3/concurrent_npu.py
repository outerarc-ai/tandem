#!/usr/bin/env python3
"""H3 NPU resident-B int8 GEMM side for iGPU+NPU concurrency test.

Modes:
  solo-full  : full N on NPU (baseline)
  solo-slice : NPU's N slice only (concurrency baseline)
  concurrent : NPU's N slice, aligned to --epoch with the iGPU process
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPU_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "npu"))
for p in (HERE, NPU_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from ml_dtypes import bfloat16

# name, M, K, N_full, N_slice, k_tile, m_chunk
LAYERS = [
    ("qkv", 4352, 5376, 21504, 8704, 768, 1),
    ("fc1", 4352, 5376, 28672, 11520, 768, 1),
    ("fc2", 4608, 14336, 5376, 2048, 512, 2),
    ("out", 4608, 7168, 5376, 2048, 512, 2),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["solo-full", "solo-slice", "concurrent"],
                    required=True)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--epoch", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import aie.utils as aie_utils
    from aie.utils.hostruntime.xrtruntime.tensor import XRTTensor
    from iron.common.context import AIEContext
    from iron_i8.op import GEMM

    ctx = AIEContext()
    rng = np.random.default_rng(1234)
    prepared = []
    for name, M, K, n_full, n_slice, k_tile, m_chunk in LAYERS:
        N = n_full if args.mode == "solo-full" else n_slice
        t0 = time.perf_counter()
        op = GEMM(M=M, K=K, N=N, tile_n=64, k_tile=k_tile, m_chunk=m_chunk,
                  context=ctx)
        op.compile()
        run = op.get_callable()
        compile_s = time.perf_counter() - t0
        A = rng.integers(-127, 128, size=(M, K), dtype=np.int8)
        B = rng.integers(-127, 128, size=(K, N), dtype=np.int8)
        t1 = time.perf_counter()
        Bp = op.pack_B(B)
        pack_s = time.perf_counter() - t1
        C = XRTTensor((M, N), dtype=bfloat16)
        xa = XRTTensor.from_torch(__import__("torch").from_numpy(A).flatten())
        xb = XRTTensor.from_torch(__import__("torch").from_numpy(Bp))
        for _ in range(args.warm):
            run(xa, xb, C)
        prepared.append((name, M, K, N, k_tile, m_chunk, compile_s, pack_s,
                         op, run, xa, xb, C))
        print(f"[npu] prepared {name} N={N} compile={compile_s:.1f}s "
              f"pack={pack_s:.2f}s", flush=True)

    while time.time() < args.epoch:
        time.sleep(0.01)

    t_start = time.perf_counter()
    rows = []
    for (name, M, K, N, k_tile, m_chunk, compile_s, pack_s,
         op, run, xa, xb, C) in prepared:
        us = []
        for _ in range(args.iters):
            r = run(xa, xb, C)
            us.append(r.npu_time / 1e3)
        mean_us = sum(us) / len(us)
        # useful H3 flops use the unpadded M=4160; M above is the NPU tile pad
        flops = 2 * 4160 * K * N
        rows.append({
            "layer": name, "M": M, "K": K, "N": N,
            "k_tile": k_tile, "m_chunk": m_chunk,
            "mean_us": round(mean_us, 2),
            "median_us": round(statistics.median(us), 2),
            "min_us": round(min(us), 2),
            "tops": round(flops / (mean_us * 1e-6) / 1e12, 3),
            "flops": flops,
        })
        print(f"[npu] {name} N={N} {mean_us/1e3:.3f} ms "
              f"{flops/(mean_us*1e-6)/1e12:.2f} TOPS", flush=True)
    t_end = time.perf_counter()

    out = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "side": "npu", "mode": args.mode, "iters": args.iters,
        "epoch": args.epoch,
        "window_s": round(t_end - args.epoch, 4),
        "loop_wall_s": round(t_end - t_start, 4),
        "rows": rows,
        "total_flops": sum(r["flops"] for r in rows) * args.iters,
    }
    out["aggregate_tops"] = round(
        out["total_flops"] / out["loop_wall_s"] / 1e12, 3) if out["loop_wall_s"] else 0
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[npu] wrote {args.out} wall={out['loop_wall_s']:.3f}s "
          f"agg={out['aggregate_tops']:.2f} TOPS", flush=True)


if __name__ == "__main__":
    main()
