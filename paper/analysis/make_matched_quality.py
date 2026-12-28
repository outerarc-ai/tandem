#!/usr/bin/env python3
"""Aggregate matched-initial-latent quality metrics for the 5-prompt subset.

Reads PNG pairs from paper/matched_{1024,2048}/ (Tandem) and the SGLang
run directories, and writes matched_quality.json. Images are not committed;
pass --root when running outside the paper directory.
"""
import argparse
import json
import os
import statistics as st
import numpy as np
from PIL import Image

PROMPTS = ("p01", "p03", "p08", "p15", "p20")


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def metrics(pa, pb, blk=64, lpips_model=None):
    a, b = load(pa), load(pb)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    d = a - b
    h, w, _ = a.shape
    blocks = []
    for y in range(0, h - blk + 1, blk):
        for x in range(0, w - blk + 1, blk):
            m = float(np.mean((a[y:y + blk, x:x + blk] - b[y:y + blk, x:x + blk]) ** 2))
            blocks.append(99.0 if m == 0 else 10.0 * np.log10(255.0 ** 2 / m))
    ga = np.diff(a.mean(2), axis=1).ravel(); gb = np.diff(b.mean(2), axis=1).ravel()
    gya = np.diff(a.mean(2), axis=0).ravel(); gyb = np.diff(b.mean(2), axis=0).ravel()
    gc = float((np.corrcoef(ga, gb)[0, 1] + np.corrcoef(gya, gyb)[0, 1]) / 2.0)
    lap = lambda z: z - (np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 4.0
    out = {
        "psnr": psnr, "mse": mse, "block_median": float(np.median(blocks)),
        "block_p10": float(np.percentile(blocks, 10)),
        "frac_below20": float(np.mean(np.array(blocks) < 20.0)),
        "grad_corr": gc,
        "highpass_diff": float(np.abs(lap(d.mean(2))).mean()),
    }
    try:
        from skimage.metrics import structural_similarity as _ssim
        out["ssim"] = float(_ssim(a, b, channel_axis=2, data_range=255))
    except Exception:
        pass
    if lpips_model is not None:
        import torch
        def t(z):
            x = torch.from_numpy(z.copy()).float().div(127.5).sub(1.0)
            return x.permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            out["lpips"] = float(lpips_model(t(b), t(a)).item())
    return out


def summarize(per):
    vals = [v["psnr"] for v in per.values()]
    out = {
        "n": len(vals),
        "psnr_mean": float(np.mean(vals)), "psnr_median": float(st.median(vals)),
        "psnr_min": float(min(vals)), "psnr_max": float(max(vals)),
        "block_median_mean": float(np.mean([v["block_median"] for v in per.values()])),
        "grad_corr_mean": float(np.mean([v["grad_corr"] for v in per.values()])),
        "per_prompt": per,
    }
    for key in ("ssim", "lpips"):
        xs = [v[key] for v in per.values() if key in v]
        if xs:
            out[f"{key}_mean"] = float(np.mean(xs))
            out[f"{key}_min"] = float(min(xs))
            out[f"{key}_max"] = float(max(xs))
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(here, "..")))
    ap.add_argument("--out", default=None)
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS (needs torch + lpips)")
    args = ap.parse_args()
    root = args.root
    lpips_model = None
    if args.lpips:
        import lpips
        lpips_model = lpips.LPIPS(net="alex")
    out = {"description": "Matched-initial-latent quality on the 5-prompt SGLang subset; block=64.", "matched": {}, "unmatched": {}}
    for res, sdir in ((1024, "sglang_runs_cold_1k"), (2048, "sglang_runs")):
        matched, unmatched = {}, {}
        for pid in PROMPTS:
            b = os.path.join(root, sdir, f"{pid}_s42_{res}x{res}.png")
            if res == 1024 and not os.path.exists(b):
                b = os.path.join(root, "sglang_runs_1k", f"{pid}_s42_1024x1024.png")
            m = os.path.join(root, f"matched_{res}", f"{pid}_s42.png")
            a = os.path.join(root, "h3_runs", f"{pid}_s42_{res}x{res}.png")
            matched[pid] = metrics(m, b, lpips_model=lpips_model)
            unmatched[pid] = metrics(a, b, lpips_model=lpips_model)
        out["matched"][str(res)] = summarize(matched)
        out["unmatched"][str(res)] = summarize(unmatched)
    outp = args.out or os.path.join(root, "matched_quality.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    for res in ("1024", "2048"):
        m = out["matched"][res]
        print(f"{res}: matched PSNR mean {m['psnr_mean']:.2f} median {m['psnr_median']:.2f} "
              f"range {m['psnr_min']:.2f}-{m['psnr_max']:.2f} grad {m['grad_corr_mean']:.2f}")



if __name__ == "__main__":
    main()
