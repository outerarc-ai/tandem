#!/usr/bin/env python3
"""PyTorch reference for the full MiniMax-H3-Image DiT denoise loop.

Mirrors `tandem dit-denoise`:
  refine_text (condition_proj + 2 token_refiner blocks + final_norm)
  for each of 6 PDD steps:
    t = 1 - sigma[step]; adaln = curve lookup
    packed x = [text refined | video_patch_proj(latent) | zero pad]
    50 DiT blocks (int8 qkv/out/fc1/fc2, bf16 attention/MLP/AdaLN)
    final_layer + PDD head[step] -> Euler update of image rows
Writes inputs/{text.bin,latent.bin} and {final_latent.bin,text_refined.bin}.

Usage:
  python3 ref_dit.py --ckpt <comfy.safetensors> --pdd <pdd_fused_heads.safetensors> \
      --out-dir <dir> [--text-len 8] [--latent-h 16] [--latent-w 16] \
      [--block-limit 50] [--inv-freq-file <f32[16]>] [--seed 1234]
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from ref_block import (
    HEAD_DIM,
    HIDDEN,
    INNER,
    FFN,
    NORM_EPS,
    QK_NORM_EPS,
    NUM_HEADS,
    PartialSafeTensors,
    apply_rope,
    build_rope_cache,
    gate_residual,
    int8_linear,
    modulate_rmsnorm,
    packed_attention,
    regular_hadamard,
    rmsnorm,
)

TEXT_DIM = 5120
PATCH_DIM = 96
FINAL_NORM_EPS = 1e-5
PDD_SIGMAS = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]


def bf16_add(a, b):
    return (a.float() + b.float()).to(torch.bfloat16)


def linear_bf16(x, w_bf16, b_bf16, out_features):
    return F.linear(x, w_bf16, b_bf16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pdd", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text-len", type=int, default=8)
    ap.add_argument("--latent-h", type=int, default=16)
    ap.add_argument("--latent-w", type=int, default=16)
    ap.add_argument("--block-limit", type=int, default=50)
    ap.add_argument("--inv-freq-file", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    t_len = args.text_len
    ph, pw = args.latent_h // 2, args.latent_w // 2
    img_rows = ph * pw
    used = t_len + img_rows
    seq_len = (used + 63) // 64 * 64
    cu = [0, used, seq_len]

    in_dir = os.path.join(args.out_dir, "inputs")
    os.makedirs(in_dir, exist_ok=True)

    text = torch.randn(t_len, TEXT_DIM, device=dev).to(torch.bfloat16)
    latent = torch.randn(img_rows, PATCH_DIM, device=dev, dtype=torch.float32)
    text.cpu().contiguous().view(torch.int16).numpy().view(np.uint16).tofile(
        os.path.join(in_dir, "text.bin")
    )
    latent.cpu().numpy().astype("<f4").tofile(os.path.join(in_dir, "latent.bin"))

    st = PartialSafeTensors(args.ckpt)
    pdd_st = PartialSafeTensors(args.pdd)
    adaln_table = st.get("adaln_t_table").float().to(dev)
    if args.inv_freq_file:
        inv_freq = torch.from_numpy(np.fromfile(args.inv_freq_file, dtype="<f4").copy()).to(dev)
    else:
        inv_freq = st.get("rope.inv_freq").float().to(dev)

    # ---- text refinement (bf16) ----
    cond_w = st.get("condition_proj.weight").to(dev)
    cond_b = st.get("condition_proj.bias").to(dev)
    x = F.linear(text, cond_w, cond_b)
    for i in range(2):
        p = f"token_refiner.blocks.{i}"
        n1 = st.get(f"{p}.norm1.weight").to(dev)
        n2 = st.get(f"{p}.norm2.weight").to(dev)
        qn = st.get(f"{p}.attn.q_norm.weight").to(dev)
        kn = st.get(f"{p}.attn.k_norm.weight").to(dev)
        qkv_w = st.get(f"{p}.attn.qkv_proj.weight").to(dev)
        out_w = st.get(f"{p}.attn.out_proj.weight").to(dev)
        fc1_w = st.get(f"{p}.mlp.fc1.weight").to(dev)
        fc2_w = st.get(f"{p}.mlp.fc2.weight").to(dev)
        h = rmsnorm(x, n1, NORM_EPS)
        qkv = F.linear(h, qkv_w)
        q, k, v = qkv.split(INNER, dim=-1)
        q = q.reshape(t_len, NUM_HEADS, HEAD_DIM)
        k = k.reshape(t_len, NUM_HEADS, HEAD_DIM)
        v = v.reshape(t_len, NUM_HEADS, HEAD_DIM)
        q = rmsnorm(q, qn, QK_NORM_EPS)
        k = rmsnorm(k, kn, QK_NORM_EPS)
        attn = packed_attention(q, k, v, [0, t_len]).reshape(t_len, INNER)
        o = F.linear(attn, out_w)
        x = bf16_add(x, o)
        h2 = rmsnorm(x, n2, NORM_EPS)
        fc1 = F.linear(h2, fc1_w)
        gate, up = fc1.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        fc2 = F.linear(mid, fc2_w)
        x = bf16_add(x, fc2)
    refined = rmsnorm(x, st.get("token_refiner.final_norm.weight").to(dev), FINAL_NORM_EPS)

    # ---- positions / rope cache ----
    positions = torch.zeros(seq_len, 3, dtype=torch.float64)
    for i in range(t_len):
        positions[i, 0] = float(i)
    sqrt_area = math.sqrt(args.latent_h * args.latent_w)
    def axis(dim, patch):
        n = dim // patch
        ratio = dim / sqrt_area
        left = (1.0 - ratio) / 2.0
        right = left + ratio
        return [float((left + (right - left) * i / n) * 32.0) for i in range(n)]
    h_grid = axis(args.latent_h, 2)
    w_grid = axis(args.latent_w, 2)
    for r in range(img_rows):
        hh, ww = r // pw, r % pw
        positions[t_len + r] = torch.tensor([float(t_len), h_grid[hh], w_grid[ww]], dtype=torch.float64)
    cache = build_rope_cache(positions.to(dev), inv_freq)
    idx = torch.zeros(seq_len, dtype=torch.long, device=dev)
    idx[:t_len] = 1

    # ---- model weights ----
    patch_w = st.get("video_patch_proj.weight").float().to(dev)
    patch_b = st.get("video_patch_proj.bias").float().to(dev)
    final_norm = st.get("final_layer.norm.weight").to(dev)
    final_adaln_w = st.get("final_layer.adaln_proj.linear.weight").float().to(dev)
    final_adaln_b = st.get("final_layer.adaln_proj.linear.bias").float().to(dev)
    pdd_w = pdd_st.get("video_out.weight").float().to(dev)
    pdd_b = pdd_st.get("video_out.bias").float().to(dev)

    hmat = regular_hadamard(256).to(dev)
    blocks = []
    for b in range(args.block_limit):
        p = f"blocks.{b}"
        blk = {
            "norm1": st.get(f"{p}.norm1.weight").to(dev),
            "norm2": st.get(f"{p}.norm2.weight").to(dev),
            "q_norm": st.get(f"{p}.attn.q_norm.weight").to(dev),
            "k_norm": st.get(f"{p}.attn.k_norm.weight").to(dev),
            "qkv_w": st.get(f"{p}.attn.qkv_proj.weight").to(dev),
            "qkv_s": st.get(f"{p}.attn.qkv_proj.weight_scale").float().reshape(-1).to(dev),
            "out_w": st.get(f"{p}.attn.out_proj.weight").to(dev),
            "out_s": st.get(f"{p}.attn.out_proj.weight_scale").float().reshape(-1).to(dev),
            "fc1_w": st.get(f"{p}.mlp.fc1.weight").to(dev),
            "fc1_s": st.get(f"{p}.mlp.fc1.weight_scale").float().reshape(-1).to(dev),
            "fc2_w": st.get(f"{p}.mlp.fc2.weight").to(dev),
            "fc2_s": st.get(f"{p}.mlp.fc2.weight_scale").float().reshape(-1).to(dev),
            "adaln_w": st.get(f"{p}.adaln_proj.linear.weight").float().to(dev),
            "adaln_b": st.get(f"{p}.adaln_proj.linear.bias").float().to(dev),
        }
        blocks.append(blk)
    print(f"loaded {len(blocks)} blocks", flush=True)

    sigmas = [np.float32(s) for s in PDD_SIGMAS]
    for step in range(len(sigmas) - 1):
        t = np.float32(1.0) - sigmas[step]
        pos = min(max(float(t), 0.0), 1.0) * (adaln_table.shape[0] - 1)
        lower = min(int(math.floor(pos)), adaln_table.shape[0] - 2)
        frac = pos - lower
        adaln = (adaln_table[lower] + frac * (adaln_table[lower + 1] - adaln_table[lower])).reshape(1, 8)

        x = torch.zeros(seq_len, HIDDEN, dtype=torch.bfloat16, device=dev)
        x[:t_len] = refined
        vemb = F.linear(latent, patch_w, patch_b).to(torch.bfloat16)
        x[t_len:t_len + img_rows] = vemb

        for blk in blocks:
            adaln_out = F.linear(adaln, blk["adaln_w"], blk["adaln_b"])
            params = adaln_out.view(3, 6, HIDDEN)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                params[:, i, :] for i in range(6)
            )
            h = modulate_rmsnorm(x, blk["norm1"], shift_msa, scale_msa, idx, NORM_EPS)
            qkv = int8_linear(h, blk["qkv_w"], blk["qkv_s"], hmat)
            q, k, v = qkv.split(INNER, dim=-1)
            q = q.reshape(seq_len, NUM_HEADS, HEAD_DIM)
            k = k.reshape(seq_len, NUM_HEADS, HEAD_DIM)
            v = v.reshape(seq_len, NUM_HEADS, HEAD_DIM)
            q = rmsnorm(q, blk["q_norm"], QK_NORM_EPS)
            k = rmsnorm(k, blk["k_norm"], QK_NORM_EPS)
            q = apply_rope(q, cache)
            k = apply_rope(k, cache)
            attn = packed_attention(q, k, v, cu).reshape(seq_len, INNER)
            out = int8_linear(attn, blk["out_w"], blk["out_s"], hmat)
            x1 = gate_residual(x, gate_msa, out, idx)
            h2 = modulate_rmsnorm(x1, blk["norm2"], shift_mlp, scale_mlp, idx, NORM_EPS)
            hidden = int8_linear(h2, blk["fc1_w"], blk["fc1_s"], hmat)
            gate, up = hidden.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            mlp = int8_linear(mid, blk["fc2_w"], blk["fc2_s"], hmat)
            x = gate_residual(x1, gate_mlp, mlp, idx)

        # final layer
        fout = F.linear(adaln, final_adaln_w, final_adaln_b).view(1, 2, HIDDEN)
        shift, scale = fout[:, 0, :], fout[:, 1, :]
        h = modulate_rmsnorm(x, final_norm, shift, scale, torch.zeros(seq_len, dtype=torch.long, device=dev), FINAL_NORM_EPS)
        video = F.linear(h.float(), pdd_w[step], pdd_b[step])
        dt = float(sigmas[step] - sigmas[step + 1])
        latent = latent + dt * video[t_len:t_len + img_rows]

    out_dir = args.out_dir
    latent.cpu().numpy().astype("<f4").tofile(os.path.join(out_dir, "final_latent.bin"))
    refined.cpu().contiguous().view(torch.int16).numpy().view(np.uint16).tofile(
        os.path.join(out_dir, "text_refined.bin")
    )
    lf = latent.float()
    print(
        json.dumps(
            {
                "kind": "ref_dit",
                "text_len": t_len,
                "latent_h": args.latent_h,
                "latent_w": args.latent_w,
                "img_rows": img_rows,
                "seq_len": seq_len,
                "blocks": len(blocks),
                "mean": float(lf.mean()),
                "rms": float(lf.pow(2).mean().sqrt()),
            }
        )
    )


if __name__ == "__main__":
    main()
