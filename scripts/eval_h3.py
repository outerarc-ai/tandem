#!/usr/bin/env python3
"""Run H3 generation over prompts x seeds x resolutions and record metrics.

Pure stdlib; invokes the `tandem` binary for each run. Writes JSONL incrementally
and a CSV summary. Use --dry-run to print commands without executing or
creating files.

Example:
  python3 scripts/eval_h3.py \
    --engine engine/target/release/tandem \
    --model-dir /path/to/config --dit /path/to/dit_aligned.safetensors \
    --te /path/to/te_aligned.safetensors --vae /path/to/vae.safetensors \
    --pdd /path/to/config/pdd_fused_heads.safetensors \
    --prompts benchmarks/prompts_20.json --seeds 42,43,44 --widths 1024,2048 \
    --out-dir runs/h3 --env H3_DUAL=1 --env H3_PROFILE=0
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time


def load_prompts(path):
    data = json.load(open(path, "r", encoding="utf-8"))
    out = []
    if isinstance(data, dict) and "prompts" in data:
        data = data["prompts"]
    for i, item in enumerate(data):
        if isinstance(item, str):
            out.append({"id": f"p{i+1:02d}", "prompt": item})
        elif isinstance(item, dict):
            out.append({"id": str(item.get("id", f"p{i+1:02d}")), "prompt": item["prompt"]})
        else:
            raise ValueError(f"bad prompt entry at {i}")
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_last_json(stdout):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def parse_stages(stderr, env=None):
    """Parse stage timings and dual-engine status printed by `tandem generate`."""
    stages = {}
    patterns = {
        "dit_load_s": r"\[tandem\] DiT loaded in ([0-9.]+)s",
        "te_encode_s": r"\[tandem\] TE encode done in ([0-9.]+)s",
        "denoise_s": r"\[tandem\] denoise done in ([0-9.]+)s",
        "vae_decode_s": r"\[tandem\] VAE decode done in ([0-9.]+)s",
        "rgb_convert_s": r"\[tandem\] rgb convert in ([0-9.]+)s",
        "png_encode_s": r"\[tandem\] png encode in ([0-9.]+)s",
        "total_s": r"\[tandem\] wrote .* in ([0-9.]+)s total",
    }
    for key, pat in patterns.items():
        vals = re.findall(pat, stderr)
        if vals:
            stages[key] = float(vals[-1])
    regs = re.findall(r"\[tandem\] mmap register ([0-9.]+) GB in ([0-9.]+)s", stderr)
    if regs:
        stages["register_gb"] = sum(float(g) for g, _ in regs)
        stages["register_s"] = sum(float(t) for _, t in regs)
    if "using iGPU only" in stderr:
        stages["dual_status"] = "igpu_only"
    elif "[tandem] dual: NPU slices" in stderr:
        stages["dual_status"] = "dual"
    elif (env or {}).get("H3_DUAL") == "0":
        stages["dual_status"] = "igpu_only"
    else:
        stages["dual_status"] = "unknown"
    stages["dual_enabled"] = stages["dual_status"] == "dual"
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="engine/target/release/tandem")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dit", required=True)
    ap.add_argument("--te", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--pdd", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--prompt-ids", default="", help="comma-separated prompt ids to run (e.g. p01,p03,p08,p15,p20)")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--widths", default="2048")
    ap.add_argument("--heights", default="", help="comma list; default same as widths")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE passed to tandem (repeatable)")
    ap.add_argument("--unset-env", action="append", default=[], help="env var names to remove (repeatable)")
    ap.add_argument("--extra", default="", help="extra shell-like args appended to tandem generate")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prompts = load_prompts(args.prompts)
    if args.prompt_ids:
        wanted = {x.strip() for x in args.prompt_ids.split(",") if x.strip()}
        prompts = [p for p in prompts if p["id"] in wanted]
        if not prompts:
            ap.error("no prompts matched --prompt-ids")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    heights = [int(x) for x in args.heights.split(",") if x.strip()] if args.heights else widths
    if len(heights) != len(widths):
        ap.error("--heights must have the same length as --widths")
    env = os.environ.copy()
    for k in args.unset_env:
        env.pop(k, None)
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"bad --env {kv!r}; expected KEY=VALUE")
        k, v = kv.split("=", 1)
        env[k] = v
    extra = shlex.split(args.extra) if args.extra else []

    if args.dry_run:
        for p in prompts:
            for seed in seeds:
                for w, h in zip(widths, heights):
                    out = os.path.abspath(os.path.join(args.out_dir, f"{p['id']}_s{seed}_{w}x{h}.png"))
                    cmd = [args.engine, "generate", "--model-dir", args.model_dir, "--dit", args.dit,
                           "--te", args.te, "--vae", args.vae, "--pdd", args.pdd,
                           "--prompt", p["prompt"], "--width", str(w), "--height", str(h),
                           "--seed", str(seed), "--out", out] + extra
                    env_prefix = []
                    for k in args.unset_env:
                        env_prefix.append(f"env -u {shlex.quote(k)}")
                    for kv in args.env:
                        env_prefix.append(f"{shlex.quote(kv)}")
                    prefix = " ".join(env_prefix)
                    print((prefix + " " if prefix else "") + " ".join(shlex.quote(c) for c in cmd))
        return

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "results.jsonl")
    csv_path = os.path.join(args.out_dir, "results.csv")
    rows = []
    with open(jsonl_path, "a", encoding="utf-8") as jf:
        for p in prompts:
            for seed in seeds:
                for w, h in zip(widths, heights):
                    name = f"{p['id']}_s{seed}_{w}x{h}.png"
                    out = os.path.abspath(os.path.join(args.out_dir, name))
                    if args.skip_existing and os.path.exists(out):
                        continue
                    cmd = [args.engine, "generate", "--model-dir", args.model_dir, "--dit", args.dit,
                           "--te", args.te, "--vae", args.vae, "--pdd", args.pdd,
                           "--prompt", p["prompt"], "--width", str(w), "--height", str(h),
                           "--seed", str(seed), "--out", out] + extra
                    rec = {"prompt_id": p["id"], "prompt": p["prompt"], "seed": seed,
                           "width": w, "height": h, "out": out, "cmd": cmd}
                    t0 = time.perf_counter()
                    try:
                        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
                        rec["wall_s"] = round(time.perf_counter() - t0, 3)
                        rec["returncode"] = proc.returncode
                        rec["metrics"] = parse_last_json(proc.stdout)
                        rec["stages"] = parse_stages(proc.stderr, env)
                        rec["stdout_tail"] = proc.stdout[-2000:]
                        rec["stderr_tail"] = proc.stderr[-4000:]
                    except subprocess.TimeoutExpired as e:
                        rec["wall_s"] = round(time.perf_counter() - t0, 3)
                        rec["returncode"] = -9
                        rec["error"] = "timeout"
                        rec["stages"] = {}
                        rec["stderr_tail"] = (e.stderr or "")[-4000:] if isinstance(e.stderr, str) else ""
                    rec["ok"] = rec.get("returncode") == 0 and os.path.exists(out)
                    if os.path.exists(out):
                        rec["size_bytes"] = os.path.getsize(out)
                        rec["sha256"] = sha256(out)
                    jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jf.flush()
                    rows.append(rec)
                    st = rec.get("stages", {})
                    print(f"[eval] {p['id']} seed={seed} {w}x{h} ok={rec['ok']} wall={rec.get('wall_s')}s "
                          f"dual={st.get('dual_status')} denoise={st.get('denoise_s')}", flush=True)

    if rows:
        keys = ["prompt_id", "seed", "width", "height", "ok", "wall_s", "returncode",
                "dual_status", "te_encode_s", "dit_load_s", "denoise_s", "vae_decode_s", "total_s",
                "size_bytes", "sha256", "out"]
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            wtr = csv.DictWriter(cf, fieldnames=keys, extrasaction="ignore")
            wtr.writeheader()
            for r in rows:
                flat = dict(r)
                flat.update(r.get("stages") or {})
                wtr.writerow(flat)
        print(f"[eval] wrote {jsonl_path} and {csv_path} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
