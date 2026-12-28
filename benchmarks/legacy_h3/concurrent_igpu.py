#!/usr/bin/env python3
"""H3 iGPU int8 GEMM side for iGPU+NPU concurrency test.

Runs the 4 DiT linear shapes with the tuned Triton int8 kernel from the old
H3 task.  Modes:
  solo-full  : full N on iGPU (baseline)
  solo-slice : iGPU's N slice only (concurrency baseline)
  concurrent : iGPU's N slice, aligned to --epoch with the NPU process
"""
import argparse
import json
import time
from datetime import datetime

import torch
import triton
import triton.language as tl


@triton.jit
def mm(a_ptr, b_ptr, c_ptr, M, N, K, sa_m, sa_k, sb_k, sb_n,
       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
       GM: tl.constexpr, MASK: tl.constexpr):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    ng = GM * nn
    gid = pid // ng
    fm = gid * GM
    pm = fm + ((pid % ng) % min(nm - fm, GM))
    pn = (pid % ng) // min(nm - fm, GM)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptr + rm[:, None] * sa_m + (rk[None, :] + k * BK) * sa_k,
                    mask=(rm < M)[:, None] if MASK else None, other=0)
        b = tl.load(b_ptr + (rk[:, None] + k * BK) * sb_k + rn[None, :] * sb_n,
                    mask=(rn < N)[None, :] if MASK else None, other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16),
             mask=((rm < M)[:, None] & (rn < N)[None, :]) if MASK else None)


# name, M, K, N_full, N_slice, (BM, BN, BK, GM, warps, stages)
LAYERS = [
    ("qkv", 4160, 5376, 21504, 12800, (128, 256, 64, 8, 8, 3)),
    ("fc1", 4160, 5376, 28672, 17152, (128, 128, 64, 8, 8, 3)),
    ("fc2", 4160, 14336, 5376, 3328, (128, 128, 64, 8, 8, 3)),
    ("out", 4160, 7168, 5376, 3328, (128, 256, 64, 8, 8, 3)),
]


def launch(a, b, c, cfg, M, N, K):
    BM, BN, BK, GM, w, s = cfg
    mask = (M % BM != 0) or (N % BN != 0)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    mm[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
             BM, BN, BK, GM, mask, num_warps=w, num_stages=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["solo-full", "solo-slice", "concurrent"],
                    required=True)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--epoch", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(1234)
    torch.cuda.synchronize()
    prepared = []
    for name, M, K, n_full, n_slice, cfg in LAYERS:
        N = n_full if args.mode == "solo-full" else n_slice
        a = (torch.rand(M, K, device="cuda") * 120 - 60).to(torch.int8)
        b = (torch.rand(K, N, device="cuda") * 120 - 60).to(torch.int8)
        c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        for _ in range(args.warm):
            launch(a, b, c, cfg, M, N, K)
        torch.cuda.synchronize()
        prepared.append((name, M, K, N, cfg, a, b, c))
    print(f"[igpu] prepared mode={args.mode} iters={args.iters}", flush=True)

    while time.time() < args.epoch:
        time.sleep(0.01)

    t_start = time.perf_counter()
    rows = []
    for name, M, K, N, cfg, a, b, c in prepared:
        evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
               for _ in range(args.iters)]
        for s, e in evs:
            s.record()
            launch(a, b, c, cfg, M, N, K)
            e.record()
        torch.cuda.synchronize()
        us = [s.elapsed_time(e) * 1000 for s, e in evs]
        flops = 2 * M * K * N
        mean_us = sum(us) / len(us)
        rows.append({
            "layer": name, "M": M, "K": K, "N": N, "cfg": cfg,
            "mean_us": round(mean_us, 2),
            "median_us": round(sorted(us)[len(us) // 2], 2),
            "min_us": round(min(us), 2),
            "tops": round(flops / (mean_us * 1e-6) / 1e12, 3),
            "flops": flops,
        })
        print(f"[igpu] {name} N={N} {mean_us/1e3:.3f} ms "
              f"{flops/(mean_us*1e-6)/1e12:.2f} TOPS", flush=True)
    torch.cuda.synchronize()
    t_end = time.perf_counter()

    out = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "side": "igpu", "mode": args.mode, "iters": args.iters,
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
    print(f"[igpu] wrote {args.out} wall={out['loop_wall_s']:.3f}s "
          f"agg={out['aggregate_tops']:.2f} TOPS", flush=True)


if __name__ == "__main__":
    main()
