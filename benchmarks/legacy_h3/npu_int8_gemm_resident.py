#!/usr/bin/env python3
"""Spike 1: resident/packed int8 GEMM based on flm.GEMM design (int8 A/B, int32 C)."""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = os.path.dirname(os.path.abspath(__file__))
NPU_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "npu"))
for p in (HERE, NPU_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

WARMUP = 5
ROUNDS = 5
ITERS = 10

SHAPES = [
    ("qkv_2k", 4352, 5632, 21504),
    ("fc1_2k", 4352, 5632, 28672),
    ("fc2_2k", 4352, 14336, 5376),
    ("out_2k", 4352, 7168, 5376),
    ("qkv_4k", 16640, 5632, 21504),
    ("fc1_4k", 16640, 5632, 28672),
    ("fc2_4k", 16640, 14336, 5376),
    ("out_4k", 16640, 7168, 5376),
]


def min_of_medians(fn):
    for _ in range(WARMUP):
        fn()
    meds = []
    for _ in range(ROUNDS):
        ts = []
        for _ in range(ITERS):
            ts.append(fn())
        meds.append(statistics.median(ts))
    return min(meds), [round(v, 2) for v in meds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shapes", default="")
    ap.add_argument("--tile_n", type=int, default=64)
    ap.add_argument("--k_tile", type=int, default=512)
    ap.add_argument("--m_chunk", type=int, default=1)
    ap.add_argument("--custom", default="", help="M,K,N shape override")
    ap.add_argument("--bench_iters", type=int, default=0,
                    help="Compute diagnostic: repeat the mmul on the same L1-resident A/B chunk")
    ap.add_argument("--mmul_off", action="store_true",
                    help="DMA-floor diagnostic: drop the mmul, keep the dataflow")
    args = ap.parse_args()

    import aie.utils as aie_utils
    from aie.utils.hostruntime.xrtruntime.tensor import XRTTensor
    from iron.common.context import AIEContext
    from iron_i8.op import GEMM

    ctx = AIEContext()
    result = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "tile_n": args.tile_n,
        "k_tile": args.k_tile,
        "m_chunk": args.m_chunk,
        "results": {},
        "errors": [],
    }
    rng = np.random.default_rng(1234)

    if args.smoke:
        if args.custom:
            M, K, N = [int(x) for x in args.custom.split(",")]
        else:
            M, K, N = 256, 512, 512
        op = GEMM(M=M, K=K, N=N, tile_n=args.tile_n, k_tile=args.k_tile,
                  m_chunk=args.m_chunk, context=ctx)
        print("config", op.tile_n, op.tile_ma, op.m_chunk, flush=True)
        t0 = time.perf_counter()
        op.compile()
        print("compile_s", round(time.perf_counter() - t0, 1), flush=True)
        A = rng.integers(-127, 128, size=(M, K), dtype=np.int8)
        # Format-spec weight: W_nk (N,K) int8 + per-output-channel scale (N,) f32
        W_nk = rng.integers(-127, 128, size=(N, K), dtype=np.int8)
        ws = rng.uniform(0.002, 0.02, size=N).astype(np.float32)
        Bp = op.pack_weight(W_nk, ws)
        C = XRTTensor((M, N), dtype=bfloat16)
        run = op.get_callable()
        xa = XRTTensor.from_torch(torch.from_numpy(A).flatten())
        xb = XRTTensor.from_torch(torch.from_numpy(Bp))
        r = run(xa, xb, C)
        got = C.to_torch().to(torch.float32).reshape(M, N)
        ref = (
            torch.from_numpy(A.astype(np.float32))
            @ torch.from_numpy(W_nk.astype(np.float32)).T
        ) * torch.from_numpy(ws)[None, :]
        max_err = float((got - ref).abs().max().item())
        ref_bf16 = ref.to(torch.bfloat16).to(torch.float32)
        bf16_err = float((got - ref_bf16).abs().max().item())
        rel = float(((got - ref).norm() / ref.norm()).item())
        print("smoke max_err", max_err, "bf16_err", bf16_err,
              "rel", rel, "npu_us", r.npu_time / 1e3)
        result["smoke"] = {"max_err": max_err, "bf16_err": bf16_err,
                           "rel": rel, "npu_us": r.npu_time / 1e3,
                           "packed_bytes": int(Bp.size),
                           "expected_packed_bytes": op.packed_B_size(K, N)}
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        return

    filt = set(x.strip() for x in args.shapes.split(",") if x.strip())
    shapes = SHAPES
    if args.custom:
        cm, ck, cn = [int(x) for x in args.custom.split(",")]
        shapes = [("custom", cm, ck, cn)]
    for tag, M, K, N in shapes:
        if filt and tag not in filt:
            continue
        try:
            t0 = time.perf_counter()
            op = GEMM(M=M, K=K, N=N, tile_n=args.tile_n, k_tile=args.k_tile,
                      m_chunk=args.m_chunk, context=ctx,
                      bench_iters=args.bench_iters, mmul_off=args.mmul_off)
            op.compile()
            run = op.get_callable()
            compile_s = time.perf_counter() - t0
            A = rng.integers(-127, 128, size=(M, K), dtype=np.int8)
            B = rng.integers(-127, 128, size=(K, N), dtype=np.int8)
            t1 = time.perf_counter()
            Bp = op.pack_B(B)
            pack_s = time.perf_counter() - t1
            C = XRTTensor((M, N), dtype=bfloat16)
            xa = XRTTensor.from_torch(torch.from_numpy(A).flatten())
            xb = XRTTensor.from_torch(torch.from_numpy(Bp))
            med, rms = min_of_medians(lambda: run(xa, xb, C).npu_time / 1e3)
            # The compute diagnostic repeats the mmul bench_iters times per k chunk, so the work
            # actually executed is that many times the logical FLOPs.
            flops = int(2 * M * K * N) * max(1, args.bench_iters)
            entry = {
                "M": M, "K": K, "N": N,
                "tile_n": op.tile_n, "tile_ma": op.tile_ma, "k_tile": op.k_tile,
                "m_chunk": op.m_chunk,
                "bench_iters": args.bench_iters, "mmul_off": args.mmul_off,
                "compile_s": round(compile_s, 1),
                "pack_s": round(pack_s, 2),
                "npu_median_us": round(med, 2),
                "round_medians_us": rms,
                "flops": flops,
                "npu_TOPS": round(flops / (med * 1e-6) / 1e12, 3),
            }
            result["results"][tag] = entry
            print(json.dumps(entry), flush=True)
            del A, B, Bp, C, xa, xb, op, run
        except Exception as e:
            msg = f"{tag}: {type(e).__name__}: {e}"
            result["errors"].append(msg)
            print("[resident-i8]", msg, flush=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
