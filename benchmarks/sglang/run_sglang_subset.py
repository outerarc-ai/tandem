#!/usr/bin/env python3
"""Run SGLang int8 convrot baseline over a prompt subset (external dependency).

Generates a temporary config JSON compatible with the reference baseline:
  component_residency=all=resident, minimax_h3_adaln_online=false, warmup_mode=off
and invokes `python3 -m sglang.cli.main generate --model-path ... --config ... --output-path ...`.

Requires env vars (or flags): SGLANG_MODEL_PATH, SGLANG_DIT, SGLANG_TE, SGLANG_VAE.
Optional: SGLANG_PYTHONPATH (prepended to PYTHONPATH), SGLANG_OUT.

Writes `<out-dir>/summary.jsonl` (wall time, stage times parsed from the log,
output sha256/size) and normalizes each run's PNG to
`<out-dir>/<pid>_s<seed>_<w>x<w>.png` when a single PNG is produced.

MiniMax-H3's pipeline default is `min_generation_area=2048**2`, which makes a
1024x1024 request generate at 2048x2048 and resize with LANCZOS. Pass
`--min-generation-area 1048576` to request a true 1024x1024 canvas via the
per-request sampling field.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time


def parse_stages(log_path):
    """Parse SGLang stage timers from a log (ANSI codes stripped)."""
    out = {}
    if not os.path.exists(log_path):
        return out
    text = open(log_path, encoding="utf-8", errors="ignore").read()
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    for key, pat in {
        "te_encode_s": r"MiniMaxH3TextEncodingStage\] finished in ([0-9.]+) seconds",
        "denoise_s": r"MiniMaxH3DenoisingStage\] finished in ([0-9.]+) seconds",
        "vae_decode_s": r"MiniMaxH3DecodingStage\] finished in ([0-9.]+) seconds",
        "generated_s": r"Pixel data generated successfully in ([0-9.]+) seconds",
    }.items():
        vals = re.findall(pat, text)
        if vals:
            out[key] = float(vals[-1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="benchmarks/prompts_20.json")
    ap.add_argument("--subset", default="benchmarks/sglang_subset.json")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--seeds-per-prompt", default="",
                    help="optional per-prompt seed override, e.g. 'p01=42,43,44' (semicolon-separated)")
    ap.add_argument("--widths", default="1024,2048")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--min-generation-area", type=int, default=None,
                    help="override MiniMax-H3 min_generation_area (e.g. 1048576 to generate 1024x1024 directly)")
    ap.add_argument("--out-dir", default=os.environ.get("SGLANG_OUT", "runs/sglang"))
    ap.add_argument("--model-path", default=os.environ.get("SGLANG_MODEL_PATH", ""))
    ap.add_argument("--dit", default=os.environ.get("SGLANG_DIT", ""))
    ap.add_argument("--te", default=os.environ.get("SGLANG_TE", ""))
    ap.add_argument("--vae", default=os.environ.get("SGLANG_VAE", ""))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    missing = [k for k, v in {"model-path": args.model_path, "dit": args.dit, "te": args.te, "vae": args.vae}.items() if not v]
    if missing:
        ap.error("missing paths: " + ", ".join(missing) + " (set env vars or pass flags)")
    prompts = json.load(open(args.prompts, "r", encoding="utf-8"))["prompts"]
    subset = json.load(open(args.subset, "r", encoding="utf-8"))["prompt_ids"]
    by_id = {p["id"]: p["prompt"] for p in prompts}
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    seeds_by_prompt = {}
    for item in args.seeds_per_prompt.split(";"):
        if "=" in item:
            pid, vals = item.split("=", 1)
            seeds_by_prompt[pid.strip()] = [int(x) for x in vals.split(",") if x.strip()]
    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    env = os.environ.copy()
    if env.get("SGLANG_PYTHONPATH"):
        env["PYTHONPATH"] = env["SGLANG_PYTHONPATH"] + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    if not args.dry_run:
        os.makedirs(args.out_dir, exist_ok=True)
        summary_path = os.path.join(args.out_dir, "summary.jsonl")
        summary = open(summary_path, "a", encoding="utf-8")
    else:
        summary = None

    for pid in subset:
        if pid not in by_id:
            raise SystemExit(f"prompt id {pid} not found")
        for seed in seeds_by_prompt.get(pid, seeds):
            for w in widths:
                stem = f"{pid}_s{seed}_{w}x{w}"
                out_dir = os.path.abspath(os.path.join(args.out_dir, stem))
                cfg = {
                    "model_path": os.path.abspath(args.model_path),
                    "component_weights_paths": {
                        "transformer": os.path.abspath(args.dit),
                        "text_encoder": os.path.abspath(args.te),
                        "vae": os.path.abspath(args.vae),
                    },
                    "prompt": by_id[pid],
                    "width": w,
                    "height": w,
                    "num_inference_steps": args.steps,
                    "seed": seed,
                    "component_residency": "all=resident",
                    "minimax_h3_adaln_online": False,
                    "warmup_mode": "off",
                    "output_path": out_dir,
                }
                if args.min_generation_area is not None:
                    cfg["min_generation_area"] = args.min_generation_area
                if args.dry_run:
                    print(f"# {pid} seed={seed} {w}x{w}")
                    print("python3 -m sglang.cli.main generate --model-path", shlex.quote(cfg["model_path"]),
                          "--config <tmp.json> --output-path", shlex.quote(out_dir))
                    continue
                os.makedirs(out_dir, exist_ok=True)
                cfg_path = os.path.join(out_dir, "sglang_cold_cfg.json")
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
                log_path = os.path.join(out_dir, "sglang.log")
                t0 = time.perf_counter()
                with open(log_path, "w", encoding="utf-8") as lf:
                    proc = subprocess.run([sys.executable, "-m", "sglang.cli.main", "generate",
                                           "--model-path", cfg["model_path"], "--config", cfg_path,
                                           "--output-path", out_dir],
                                          env=env, stdout=lf, stderr=subprocess.STDOUT)
                dt = time.perf_counter() - t0
                pngs = sorted(glob.glob(os.path.join(out_dir, "*.png")))
                norm = os.path.join(args.out_dir, stem + ".png")
                if len(pngs) == 1:
                    shutil.copyfile(pngs[0], norm)
                rec = {"prompt_id": pid, "seed": seed, "width": w, "height": w,
                       "wall_s": round(dt, 3), "returncode": proc.returncode,
                       "out_dir": out_dir, "pngs": pngs, "normalized_png": norm if len(pngs) == 1 else None,
                       "log": log_path, "stages": parse_stages(log_path)}
                if len(pngs) == 1:
                    rec["png_sha256"] = hashlib.sha256(open(norm, "rb").read()).hexdigest()
                    rec["png_bytes"] = os.path.getsize(norm)
                summary.write(json.dumps(rec, ensure_ascii=False) + "\n")
                summary.flush()
                print(f"[sglang] {pid} seed={seed} {w}x{w} rc={proc.returncode} wall={dt:.2f}s pngs={len(pngs)} log={log_path}", flush=True)
    if summary:
        summary.close()


if __name__ == "__main__":
    main()
