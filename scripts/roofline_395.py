#!/usr/bin/env python3
"""Roofline + dual-engine split estimator for AMD Ryzen AI MAX 395.

Pure stdlib. Inputs are model-agnostic shapes; peaks/bandwidth are defaults
measured on one 395 class machine and must be overridden with local numbers.

Examples:
  python3 roofline_395.py \
    --gemm qkv,4160,5376,21504,int8 \
    --gemm fc1,4160,5376,28672,int8 \
    --gemm fc2,4160,14336,5376,int8 \
    --gemm out,4160,7168,5376,int8 \
    --attention 1,56,4142,128,bf16 --dual

  python3 roofline_395.py --gemm qkv,4160,5376,21504,int8 --json
"""
import argparse
import json
import sys

DTYPE_BYTES = {"int8": 1, "bf16": 2, "fp16": 2, "fp32": 4}
DEFAULT_OUT = {"int8": "bf16"}


def parse_gemm(spec):
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 5:
        raise ValueError(f"bad --gemm {spec!r}; expected name,M,K,N,dtype")
    name, m, k, n, dtype = parts[0], int(parts[1]), int(parts[2]), int(parts[3]), parts[4]
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype!r}")
    return {"kind": "gemm", "name": name, "M": m, "K": k, "N": n, "dtype": dtype}


def parse_attention(spec):
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) < 4:
        raise ValueError(f"bad --attention {spec!r}; expected B,H,S,D[,dtype][,causal]")
    b, h, s, d = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    dtype = "bf16"
    causal = False
    for p in parts[4:]:
        if p == "causal":
            causal = True
        elif p in DTYPE_BYTES:
            dtype = p
        else:
            raise ValueError(f"bad --attention token {p!r}")
    return {"kind": "attention", "name": f"attn_b{b}_h{h}_s{s}_d{d}", "B": b, "H": h, "S": s, "D": d,
            "dtype": dtype, "causal": causal}


def parse_elementwise(spec):
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"bad --elementwise {spec!r}; expected name,bytes")
    return {"kind": "elementwise", "name": parts[0], "bytes": int(parts[1])}


def peak_tflops(dtype, args):
    table = {
        "int8": args.igpu_int8,
        "bf16": args.igpu_bf16,
        "fp16": args.igpu_bf16,
        "fp32": args.igpu_fp32,
    }
    return table[dtype]


def analyze(item, args):
    bw = args.bw * 1e9  # bytes/s
    if item["kind"] == "gemm":
        m, k, n, dtype = item["M"], item["K"], item["N"], item["dtype"]
        out_dtype = item.get("out_dtype") or DEFAULT_OUT.get(dtype, dtype)
        flops = 2.0 * m * k * n
        bytes_ = m * k * DTYPE_BYTES[dtype] + n * k * DTYPE_BYTES[dtype] + m * n * DTYPE_BYTES[out_dtype]
        peak = peak_tflops(dtype, args)  # TOPS/TFLOPS
        t_compute = flops / (peak * 1e12) * 1000.0
        t_mem = bytes_ / bw * 1000.0
        t_roof = max(t_compute, t_mem)
        ai = flops / bytes_ if bytes_ else 0.0
        bound = "compute" if t_compute >= t_mem else "memory"
        res = {
            "kind": "gemm", "name": item["name"], "M": m, "K": k, "N": n, "dtype": dtype,
            "flops": flops, "bytes": bytes_, "ai": ai,
            "peak_tflops": peak, "t_compute_ms": t_compute, "t_mem_ms": t_mem,
            "t_roof_ms": t_roof, "bound": bound,
        }
        if args.dual and dtype == "int8":
            rg = args.igpu_int8 * args.igpu_retention
            rn = args.npu_int8 * args.npu_retention
            alpha = rn / (rg + rn) if (rg + rn) > 0 else 0.0
            t_dual_compute = flops / ((rg + rn) * 1e12) * 1000.0
            t_dual = max(t_dual_compute, t_mem)
            res["dual"] = {
                "igpu_eff_tops": rg, "npu_eff_tops": rn,
                "npu_fraction": alpha, "npu_cols_est": alpha * n,
                "t_compute_ms": t_dual_compute, "t_roof_ms": t_dual,
                "speedup_vs_igpu": t_roof / t_dual if t_dual > 0 else 0.0,
            }
        return res

    if item["kind"] == "attention":
        b, h, s, d = item["B"], item["H"], item["S"], item["D"]
        # full: QK^T + PV = 2 * (2*S*S*D) per batch/head; causal ~ half
        flops = (2.0 if item["causal"] else 4.0) * b * h * s * s * d
        # rough minimum traffic: Q,K,V,O; scores assumed not materialized
        bytes_ = b * h * s * d * DTYPE_BYTES[item["dtype"]] * 4
        peak = peak_tflops(item["dtype"], args)
        t_compute = flops / (peak * 1e12) * 1000.0
        t_mem = bytes_ / bw * 1000.0
        t_roof = max(t_compute, t_mem)
        return {
            "kind": "attention", "name": item["name"], "B": b, "H": h, "S": s, "D": d,
            "dtype": item["dtype"], "causal": item["causal"],
            "flops": flops, "bytes": bytes_, "ai": flops / bytes_ if bytes_ else 0.0,
            "peak_tflops": peak, "t_compute_ms": t_compute, "t_mem_ms": t_mem,
            "t_roof_ms": t_roof, "bound": "compute" if t_compute >= t_mem else "memory",
        }

    # elementwise / memory-only
    bytes_ = float(item["bytes"])
    t_mem = bytes_ / bw * 1000.0
    return {
        "kind": "elementwise", "name": item["name"], "flops": 0.0, "bytes": bytes_,
        "ai": 0.0, "peak_tflops": 0.0, "t_compute_ms": 0.0, "t_mem_ms": t_mem,
        "t_roof_ms": t_mem, "bound": "memory",
    }


def fmt_ms(x):
    return f"{x:.3f}"


def print_table(results, args):
    print(f"Assumptions: BW={args.bw} GB/s; iGPU int8={args.igpu_int8} TOPS, bf16={args.igpu_bf16} TFLOPS; "
          f"NPU int8={args.npu_int8} TOPS (retention {args.npu_retention}); iGPU retention {args.igpu_retention}")
    print("Roofline = max(compute, memory) per op; sum is a sequential lower bound (no overlap).\n")
    header = f"{'name':<22} {'kind':<11} {'dtype':<5} {'FLOPs(T)':>10} {'bytes(MB)':>10} {'AI':>8} {'t_comp(ms)':>11} {'t_mem(ms)':>10} {'roof(ms)':>9} {'bound':<8}"
    print(header)
    print("-" * len(header))
    tot_comp = tot_mem = tot_roof = 0.0
    for r in results:
        tot_comp += r["t_compute_ms"]
        tot_mem += r["t_mem_ms"]
        tot_roof += r["t_roof_ms"]
        print(f"{r['name']:<22} {r['kind']:<11} {r['dtype']:<5} {r['flops']/1e12:>10.3f} "
              f"{r['bytes']/1e6:>10.1f} {r['ai']:>8.1f} {r['t_compute_ms']:>11.3f} "
              f"{r['t_mem_ms']:>10.3f} {r['t_roof_ms']:>9.3f} {r['bound']:<8}")
    print("-" * len(header))
    print(f"{'TOTAL (sequential)':<22} {'':<11} {'':<5} {'':>10} {'':>10} {'':>8} "
          f"{tot_comp:>11.3f} {tot_mem:>10.3f} {tot_roof:>9.3f}")
    overall = "compute" if tot_comp >= tot_mem else "memory"
    print(f"\nOverall sequential bound: {overall} (compute {tot_comp:.2f} ms, memory {tot_mem:.2f} ms, roof {tot_roof:.2f} ms)")
    print("Note: weights may be cached/resident; multiply activation traffic by steps and subtract reused weight reads.")
    if args.dual:
        print("\nDual-engine N-split estimate (int8 GEMMs):")
        print(f"{'name':<22} {'N':>8} {'NPU cols':>9} {'NPU frac':>9} {'dual t_comp':>12} {'dual roof':>10} {'vs iGPU':>8}")
        for r in results:
            d = r.get("dual")
            if not d:
                continue
            print(f"{r['name']:<22} {r['N']:>8} {d['npu_cols_est']:>9.0f} {d['npu_fraction']*100:>8.1f}% "
                  f"{d['t_compute_ms']:>12.3f} {d['t_roof_ms']:>10.3f} {d['speedup_vs_igpu']:>7.2f}x")
        print("Assumes linear time in N, same M/K, constant retention; round N to head/tile boundaries and verify on target.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gemm", action="append", default=[], help="name,M,K,N,dtype (dtype: int8/bf16/fp16/fp32)")
    ap.add_argument("--attention", action="append", default=[], help="B,H,S,D[,dtype][,causal]")
    ap.add_argument("--elementwise", action="append", default=[], help="name,bytes")
    ap.add_argument("--bw", type=float, default=241.0, help="unified memory bandwidth GB/s (measure locally)")
    ap.add_argument("--igpu-int8", type=float, default=40.0, help="iGPU int8 TOPS")
    ap.add_argument("--igpu-bf16", type=float, default=54.0, help="iGPU bf16/fp16 TFLOPS")
    ap.add_argument("--igpu-fp32", type=float, default=27.0, help="iGPU fp32 TFLOPS")
    ap.add_argument("--npu-int8", type=float, default=30.0, help="NPU int8 TOPS (practical, not pure compute)")
    ap.add_argument("--npu-retention", type=float, default=0.69, help="NPU concurrent retention (measure locally)")
    ap.add_argument("--igpu-retention", type=float, default=0.95, help="iGPU concurrent retention (measure locally)")
    ap.add_argument("--dual", action="store_true", help="estimate N split for iGPU+NPU concurrent int8 GEMMs")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of tables")
    args = ap.parse_args()

    items = [parse_gemm(s) for s in args.gemm] + [parse_attention(s) for s in args.attention] + \
            [parse_elementwise(s) for s in args.elementwise]
    if not items:
        ap.error("provide at least one --gemm / --attention / --elementwise")

    results = [analyze(it, args) for it in items]
    if args.json:
        json.dump({"assumptions": vars(args), "results": results}, sys.stdout, indent=2)
        print()
    else:
        print_table(results, args)


if __name__ == "__main__":
    main()
