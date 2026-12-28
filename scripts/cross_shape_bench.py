#!/usr/bin/env python3
"""Run engine GEMM benchmarks over a shape list (H3 + cross-model shapes).

Reads JSON: {"gemm": [{"name","M","K","N","dtype":"int8"|"bf16"}...]}.
- int8: `tandem igpu-bench`; optional `tandem npu-bench` if --npu-map provides xclbin/insts.
- bf16: `tandem bf16-bench`.
Writes JSONL + CSV. NPU configs must be built separately (see npu/README.md).

Example:
  python3 scripts/cross_shape_bench.py --engine engine/target/release/tandem \
    --config benchmarks/cross_shapes.json --out runs/cross --npu-map runs/npu_map.json
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time


def parse_json_line(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="engine/target/release/tandem")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--npu-map", default="", help="JSON mapping shape name -> {xclbin, insts, k_tile, ct_k, n_tile}")
    ap.add_argument("--dev", action="store_true", help="pass --dev to iGPU/bf16 bench")
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.config, "r", encoding="utf-8"))
    shapes = cfg.get("gemm", [])
    npu_map = json.load(open(args.npu_map, "r", encoding="utf-8")) if args.npu_map else {}
    all_cmds = []
    for s in shapes:
        name, m, k, n = s["name"], int(s["M"]), int(s["K"]), int(s["N"])
        dtype = s.get("dtype", "int8")
        cmds = []
        if dtype == "int8":
            cmd = [args.engine, "igpu-bench", "--m", str(m), "--k", str(k), "--n", str(n),
                   "--warm", str(args.warm), "--iters", str(args.iters)]
            if args.dev:
                cmd.append("--dev")
            cmds.append(("igpu", m, cmd))
            if name in npu_map:
                e = npu_map[name]
                m_npu = int(e.get("M", s.get("npu_M", m)))
                cmd = [args.engine, "npu-bench", "--xclbin", e["xclbin"], "--insts", e["insts"],
                       "--m", str(m_npu), "--k", str(k), "--n", str(n),
                       "--k-tile", str(e.get("k_tile", 768)), "--ct-k", str(e.get("ct_k", 128)),
                       "--n-tile", str(e.get("n_tile", 64))]
                cmds.append(("npu", m_npu, cmd))
        elif dtype == "bf16":
            cmd = [args.engine, "bf16-bench", "--m", str(m), "--n", str(n), "--k", str(k),
                   "--warm", str(args.warm), "--iters", str(args.iters)]
            if args.dev:
                cmd.append("--dev")
            cmds.append(("igpu", m, cmd))
        else:
            print(f"[skip] {name}: unsupported dtype {dtype}", file=sys.stderr)
            continue
        for engine, m_run, cmd in cmds:
            all_cmds.append((name, m, m_run, k, n, dtype, engine, cmd))

    if args.dry_run:
        for *_, cmd in all_cmds:
            print(" ".join(shlex.quote(c) for c in cmd))
        return

    os.makedirs(args.out, exist_ok=True)
    jsonl = os.path.join(args.out, "cross_shapes.jsonl")
    rows = []
    with open(jsonl, "a", encoding="utf-8") as jf:
        for name, m, m_run, k, n, dtype, engine, cmd in all_cmds:
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            rec = {"name": name, "M": m, "M_run": m_run, "K": k, "N": n, "dtype": dtype, "engine": engine,
                   "returncode": proc.returncode, "wall_s": round(time.perf_counter() - t0, 3),
                   "result": parse_json_line(proc.stdout), "stderr_tail": proc.stderr[-2000:]}
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            rows.append(rec)
            print(f"[bench] {name} {engine} rc={proc.returncode} result={rec['result']}", flush=True)

    if rows:
        keys = ["name", "M", "M_run", "K", "N", "dtype", "engine", "returncode", "wall_s"]
        with open(os.path.join(args.out, "cross_shapes.csv"), "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)


if __name__ == "__main__":
    main()
