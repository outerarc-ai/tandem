#!/usr/bin/env python3
"""Paired dual-engine vs iGPU-only ablation at 2048^2 on the lighthouse prompt."""
import argparse, hashlib, json, os, re, subprocess, time

def parse(stderr):
    out = {}
    for k, pat in {
        "te_encode_s": r"TE encode done in ([0-9.]+)s",
        "dit_load_s": r"DiT loaded in ([0-9.]+)s",
        "denoise_s": r"denoise done in ([0-9.]+)s",
        "vae_decode_s": r"VAE decode done in ([0-9.]+)s",
        "total_s": r"wrote .* in ([0-9.]+)s total",
    }.items():
        m = re.findall(pat, stderr)
        if m: out[k] = float(m[-1])
    out["dual"] = bool(re.search(r"\[(?:tandem|h3)\] dual: NPU slices", stderr)) and "using iGPU only" not in stderr
    return out


def prompt_from_log(stderr):
    m = re.search(r"prompt tokens: (\d+)", stderr)
    return int(m.group(1)) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True); ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dit", required=True); ap.add_argument("--te", required=True)
    ap.add_argument("--vae", required=True); ap.add_argument("--pdd", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prompt", default="A lone lighthouse on a basalt cliff at dusk, cold blue sea mist rolling over black rocks, warm amber lamp glowing against a soft gradient sky, ultra detailed, photorealistic, 16k, crisp rock textures")
    ap.add_argument("--width", type=int, default=2048); ap.add_argument("--height", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    with open(os.path.join(args.out_dir, "results.jsonl"), "w") as jf:
        for rep in range(args.reps):
            for arm in ("dual", "igpu"):
                env = os.environ.copy()
                env["H3_PROFILE"] = "0"; env["H3_LOAD_THREADS"] = "24"; env["H3_VAE_BATCH"] = "9"
                if arm == "igpu": env["H3_DUAL"] = "0"
                else: env.pop("H3_DUAL", None)
                out = os.path.abspath(os.path.join(args.out_dir, f"{arm}_r{rep}.png"))
                cmd = [args.engine, "generate", "--model-dir", args.model_dir, "--dit", args.dit,
                       "--te", args.te, "--vae", args.vae, "--pdd", args.pdd,
                       "--prompt", args.prompt, "--width", str(args.width), "--height", str(args.height),
                       "--seed", str(args.seed), "--out", out]
                t0 = time.perf_counter()
                p = subprocess.run(cmd, env=env, capture_output=True, text=True)
                rec = {"arm": arm, "rep": rep, "rc": p.returncode, "wall_s": round(time.perf_counter()-t0, 3),
                       "prompt": args.prompt, "width": args.width, "height": args.height, "seed": args.seed,
                       "prompt_tokens": prompt_from_log(p.stderr),
                       "stages": parse(p.stderr), "ok": p.returncode == 0 and os.path.exists(out)}
                if os.path.exists(out):
                    rec["md5"] = hashlib.md5(open(out, "rb").read()).hexdigest()
                    rec["size"] = os.path.getsize(out)
                jf.write(json.dumps(rec) + "\n"); jf.flush()
                rows.append(rec)
                print(f"[dual_ab] {arm} r{rep} wall={rec['wall_s']} denoise={rec['stages'].get('denoise_s')} dual={rec['stages'].get('dual')}", flush=True)
    print(json.dumps(rows))

if __name__ == "__main__":
    main()
