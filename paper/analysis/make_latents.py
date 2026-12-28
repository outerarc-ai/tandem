#!/usr/bin/env python3
"""Regenerate the SGLang initial latents passed to Tandem via --latent.

Run on the SGLang machine (needs torch and CUDA/ROCm):
  python3 analysis/make_latents.py --out-dir .
Writes latent_sglang_512.bin, latent_sglang_1k.bin, and latent_sglang_2k.bin.
"""
import argparse

import torch


def rows(lh, lw, seed=42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = torch.randn(1, 24, 1, lh, lw, generator=g, device="cuda", dtype=torch.float32)
    return (
        n.cpu()
        .reshape(1, 24, 1, lh // 2, 2, lw // 2, 2)
        .permute(0, 2, 3, 5, 1, 4, 6)
        .reshape(-1, 96)
        .contiguous()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    for lh, lw, name in [(32, 32, "512"), (64, 64, "1k"), (128, 128, "2k")]:
        path = f"{args.out_dir}/latent_sglang_{name}.bin"
        rows(lh, lw).numpy().astype("<f4").tofile(path)
        print("wrote", path)


if __name__ == "__main__":
    main()
