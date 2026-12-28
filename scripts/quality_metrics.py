#!/usr/bin/env python3
"""Compute PSNR / SSIM / LPIPS between reference and candidate image folders.

Requires: numpy + Pillow for PSNR (always), scikit-image for SSIM (optional),
torch + lpips for LPIPS (optional). Missing optional deps are reported, not fatal.

Example:
  python3 scripts/quality_metrics.py --ref-dir ref --cand-dir cand --out metrics.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return None, 0.0
    return 10.0 * np.log10(1.0 / mse), mse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--pattern", default="*.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lpips", action="store_true", help="compute LPIPS (needs torch + lpips)")
    args = ap.parse_args()

    refs = {os.path.basename(p): p for p in glob.glob(os.path.join(args.ref_dir, args.pattern))}
    cands = {os.path.basename(p): p for p in glob.glob(os.path.join(args.cand_dir, args.pattern))}
    names = sorted(set(refs) & set(cands))
    if not names:
        print("no matching images", file=sys.stderr)
        sys.exit(2)

    ssim_fn = None
    try:
        from skimage.metrics import structural_similarity
        ssim_fn = structural_similarity
    except Exception:
        pass
    lpips_model = None
    if args.lpips:
        try:
            import torch
            import lpips
            lpips_model = lpips.LPIPS(net="alex")
            lpips_model.eval()
        except Exception as e:
            print(f"[warn] LPIPS unavailable: {type(e).__name__}: {e}", file=sys.stderr)

    results = []
    for n in names:
        a, b = load_rgb(refs[n]), load_rgb(cands[n])
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch for {n}: {a.shape} vs {b.shape}")
        p, mse = psnr(a, b)
        r = {"name": n, "psnr": p, "mse": mse, "identical": p is None}
        if ssim_fn is not None:
            r["ssim"] = float(ssim_fn(a, b, channel_axis=2, data_range=1.0))
        if lpips_model is not None:
            import torch
            ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0) * 2 - 1
            tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0) * 2 - 1
            with torch.no_grad():
                r["lpips"] = float(lpips_model(ta, tb).item())
        results.append(r)

    def mean(key):
        vals = [r[key] for r in results if key in r and r[key] is not None and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else None

    summary = {"n": len(results), "psnr_mean": mean("psnr"), "ssim_mean": mean("ssim"), "lpips_mean": mean("lpips"),
               "identical_pairs": sum(1 for r in results if r.get("identical")),
               "missing": {"ssim": ssim_fn is None, "lpips": lpips_model is None}}
    out = {"summary": summary, "pairs": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
