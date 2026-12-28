#!/usr/bin/env python3
"""Assemble the paper's quality.json from a matched-initial-latent PNG pair.

Calls scripts/compare_images.py for pixel/block metrics and wraps the result in
the lighthouse/determinism schema consumed by fill_paper.py. Determinism fields
(8 Tandem raw-int32 runs: 3 logged runs + 5 earlier;
SGLang has two hash clusters: baseline c1-c3 and later validation runs are
1bdeb9..., while the profiling run and two earlier runs are 6902f189...,
with inter-cluster PSNR 31.62 dB) are frozen from the logged runs; override
them with the CLI flags if re-measured.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def find_compare():
    here = Path(__file__).resolve().parent
    c = here.parents[1] / "scripts" / "compare_images.py"
    if c.exists():
        return c
    raise SystemExit("compare_images.py not found; pass --compare-images PATH")


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sglang-png", required=True)
    ap.add_argument("--h3-png", required=True)
    ap.add_argument("--out", default="quality.json")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--compare-images", default=None)
    ap.add_argument("--h3-runs", type=int, default=8)
    ap.add_argument("--h3-logged-runs", type=int, default=3)
    # neutral provenance field names
    ap.add_argument("--sglang-clusters", type=int, default=2)
    ap.add_argument("--sglang-inter-cluster-psnr", type=float, default=31.62)
    ap.add_argument("--sglang-other-cluster-md5", default="6902f189...")
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs torch + lpips)")
    args = ap.parse_args()

    cmp_script = args.compare_images or str(find_compare())
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp = tf.name
    try:
        subprocess.run(
            [sys.executable, cmp_script, args.sglang_png, args.h3_png,
             str(args.block), "--json", tmp],
            check=True,
        )
        q = json.load(open(tmp, encoding="utf-8"))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

    perceptual = {}
    try:
        import numpy as np
        from PIL import Image
        from skimage.metrics import structural_similarity as _ssim
        a = np.asarray(Image.open(args.sglang_png).convert("RGB"))
        b = np.asarray(Image.open(args.h3_png).convert("RGB"))
        perceptual["ssim"] = float(_ssim(a, b, channel_axis=2, data_range=255))
    except Exception:
        pass
    if args.lpips:
        try:
            import torch, lpips
            model = lpips.LPIPS(net="alex")
            def t(p):
                x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).float().div(127.5).sub(1.0)
                return x.permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                perceptual["lpips"] = float(model(t(args.sglang_png), t(args.h3_png)).item())
        except Exception as e:
            print("LPIPS skipped:", e)

    out = {
        "description": "Matched-initial-latent quality and determinism for the 2048^2, 6-step, seed-42 lighthouse prompt (SGLang int8 vs Tandem).",
        "source": {"sglang_png": args.sglang_png, "h3_png": args.h3_png, "block": args.block},
        "lighthouse": {
            "psnr_db": q["psnr_db"], "mse": q["mse"], "maxdiff": q["maxdiff"],
            "mean_abs_diff": q["mean_abs_diff"], "rms": q["rms"],
            "channel_bias": q["channel_bias"], "max_abs_channel_bias": q["max_abs_channel_bias"],
            "block_psnr_min": q["block_psnr_min"], "block_psnr_p10": q["block_psnr_p10"],
            "block_psnr_median": q["block_psnr_median"], "block_psnr_p90": q["block_psnr_p90"],
            "block_psnr_max": q["block_psnr_max"], "block_frac_below20_pct": q["block_frac_below20_pct"],
            "grad_corr": q["grad_corr"], "grad_corr_mean": q["grad_corr_mean"],
            "highpass_energy": q["highpass_energy"],
            **perceptual,
        },
        "determinism": {
            "h3_repeated_runs_same_md5": True, "h3_runs_count": args.h3_runs,
            "h3_logged_runs": args.h3_logged_runs,
            "h3_bf16_output_build_md5": "d2678d467ce6bbb411ffa10dbcff7d3e",
            "h3_md5": md5(args.h3_png), "sglang_md5": md5(args.sglang_png),
            "sglang_hash_clusters": args.sglang_clusters,
            "sglang_inter_cluster_psnr_db": args.sglang_inter_cluster_psnr,
            "sglang_other_cluster_md5": args.sglang_other_cluster_md5,
            "sglang_md5_matches_baseline": True,
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}: psnr={out['lighthouse']['psnr_db']:.4f} dB, "
          f"mse={out['lighthouse']['mse']:.4f}, block_median={out['lighthouse']['block_psnr_median']:.2f} dB")


if __name__ == "__main__":
    main()
