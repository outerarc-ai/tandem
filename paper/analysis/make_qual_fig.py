#!/usr/bin/env python3
"""Qualitative matched-latent comparison figure (SGLang int8 vs Tandem).

Usage:
  python3 analysis/make_qual_fig.py --root /path/to/paper --out figures/fig_qual
Requires: numpy, Pillow, matplotlib, scikit-image. Inputs:
  <root>/quality_pair/sglang_lh_2k.png   (SGLang lighthouse; committed)
  <root>/quality_pair/tandem_lh_2k.png      (Tandem lighthouse; committed)
  <root>/sglang_runs/p08_s42_2048x2048.png          (SGLang p08; not committed)
  <root>/matched_2048/p08_s42.png                   (Tandem p08; not committed)
  <root>/sglang_runs/p20_s42_2048x2048.png          (SGLang p20; not committed)
  <root>/matched_2048/p20_s42.png                   (Tandem p20; not committed)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


def load(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64)


def small(img, side=768):
    return np.asarray(Image.fromarray(img.astype(np.uint8)).resize((side, side), Image.LANCZOS)).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = args.root
    out = args.out or os.path.join(root, "figures", "fig_qual")
    rows = [
        ("Lighthouse (2048²)", os.path.join(root, "quality_pair", "sglang_lh_2k.png"),
         os.path.join(root, "quality_pair", "tandem_lh_2k.png")),
        ("p08 (2048², best subset)", os.path.join(root, "sglang_runs", "p08_s42_2048x2048.png"),
         os.path.join(root, "matched_2048", "p08_s42.png")),
        ("p20 (2048², hardest subset)", os.path.join(root, "sglang_runs", "p20_s42_2048x2048.png"),
         os.path.join(root, "matched_2048", "p20_s42.png")),
    ]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10.2, 10.8))
    for r, (name, pa, pb) in enumerate(rows):
        a, b = load(pa), load(pb)
        mse = float(np.mean((a - b) ** 2))
        psnr = 10.0 * np.log10(255.0 ** 2 / mse)
        sv = float(ssim(a, b, channel_axis=2, data_range=255))
        d = np.clip(np.abs(a - b) * 4.0, 0, 255)
        for c, (img, title) in enumerate(((small(a), "SGLang int8"), (small(b), "Tandem (matched latent)"), (small(d), "|diff| ×4"))):
            ax = axes[r, c]
            ax.imshow(img.astype(np.uint8))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=12, pad=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=11, labelpad=10)
            if c == 1:
                ax.set_xlabel(f"PSNR {psnr:.2f} dB, SSIM {sv:.3f}", fontsize=10, labelpad=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
