#!/usr/bin/env python3
"""Compare two 8-bit images to classify the difference as numeric noise vs structural.

Usage: python3 compare_images.py a.png b.png [block] [--json out.json]
Reports global PSNR/SSIM-ish stats, per-channel bias, block-PSNR spread, and a
structure check (gradient correlation) so a low PSNR can be attributed.
"""
import argparse
import json
import sys
import numpy as np
from PIL import Image


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse), mse


def grad(x):
    gx = np.diff(x, axis=1)
    gy = np.diff(x, axis=0)
    return gx, gy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_a")
    ap.add_argument("file_b")
    ap.add_argument("block", nargs="?", type=int, default=64)
    ap.add_argument("--json", dest="json_out", help="also write structured metrics to this JSON file")
    args = ap.parse_args()
    pa, pb, blk = args.file_a, args.file_b, args.block
    a, b = load(pa), load(pb)
    if a.shape != b.shape:
        print(f"shape mismatch {a.shape} vs {b.shape}")
        return 1
    h, w, _ = a.shape
    p, mse = psnr(a, b)
    d = a - b
    biases = [float(d[..., i].mean()) for i in range(3)]
    out = {
        "file_a": pa, "file_b": pb, "width": w, "height": h, "block": blk,
        "psnr_db": float(p), "mse": float(mse), "maxdiff": int(np.abs(d).max()),
        "mean_abs_diff": float(np.abs(d).mean()), "rms": float(np.sqrt((d ** 2).mean())),
        "channel_bias": biases, "max_abs_channel_bias": max(abs(x) for x in biases),
    }
    print(f"file_a={pa}\nfile_b={pb}\nsize={w}x{h}")
    print(f"psnr_db={p:.4f} mse={mse:.4f} maxdiff={int(np.abs(d).max())}")
    print(f"mean_abs_diff={np.abs(d).mean():.3f} rms={np.sqrt((d ** 2).mean()):.3f}")
    for i, c in enumerate("RGB"):
        print(f"  {c}: a_mean={a[..., i].mean():7.3f} b_mean={b[..., i].mean():7.3f} "
              f"bias={d[..., i].mean():+7.3f} a_std={a[..., i].std():7.3f} b_std={b[..., i].std():7.3f}")

    # block PSNR spread: structural mismatch shows up as a heavy low tail
    ps = []
    for y in range(0, h - blk + 1, blk):
        for x in range(0, w - blk + 1, blk):
            ps.append(psnr(a[y:y + blk, x:x + blk], b[y:y + blk, x:x + blk])[0])
    ps = np.array(ps)
    out.update({
        "block_psnr_min": float(ps.min()), "block_psnr_p10": float(np.percentile(ps, 10)),
        "block_psnr_median": float(np.median(ps)), "block_psnr_p90": float(np.percentile(ps, 90)),
        "block_psnr_max": float(ps.max()), "block_frac_below20": float(np.mean(ps < 20)),
        "block_frac_below20_pct": float(100.0 * np.mean(ps < 20)),
    })
    print(f"block{blk}_psnr: min={ps.min():.2f} p10={np.percentile(ps,10):.2f} "
          f"median={np.median(ps):.2f} p90={np.percentile(ps,90):.2f} max={ps.max():.2f} "
          f"frac_below20={np.mean(ps < 20):.3f}")

    # structure: if the two images are the same scene with numeric drift, the
    # gradient fields stay highly correlated; a real implementation difference
    # (shifted geometry) drops it.
    ga, gb = grad(a.mean(2)), grad(b.mean(2))
    corrs = {}
    for name, (x, y) in (("gx", (ga[0].ravel(), gb[0].ravel())), ("gy", (ga[1].ravel(), gb[1].ravel()))):
        c = float(np.corrcoef(x, y)[0, 1])
        corrs[name] = c
        print(f"grad_{name}_corr={c:.4f}")
    out["grad_corr"] = corrs
    out["grad_corr_mean"] = float(np.mean(list(corrs.values())))

    # noise floor estimate: high-pass of the difference vs high-pass of each image
    lap = lambda z: z - (np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 4.0
    hp = (float(np.abs(lap(a.mean(2))).mean()), float(np.abs(lap(b.mean(2))).mean()),
          float(np.abs(lap(d.mean(2))).mean()))
    out["highpass_energy"] = {"a": hp[0], "b": hp[1], "diff": hp[2]}
    print(f"highpass_energy: a={hp[0]:.3f} b={hp[1]:.3f} diff={hp[2]:.3f}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
