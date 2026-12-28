#!/usr/bin/env python3
"""PyTorch reference for the Qwen3-VL 50-layer int8 TE (text-only).

Mirrors `tandem te-encode`: embedding lookup, 50 layers with int8 convrot
projections (q/k/v/o + gate/up/down), per-head q/k RMSNorm (eps 1e-6),
standard RoPE (theta 5e6) over arange(T), causal GQA (64 q / 8 kv heads),
SwiGLU MLP, no final norm. Writes ids.bin and hidden.bin.

Usage:
  python3 ref_te.py --ckpt <te.safetensors> --out-dir <dir> \
      [--tokens 24] [--layer-limit 50] [--seed 1234]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from ref_block import (
    PartialSafeTensors,
    int8_linear,
    regular_hadamard,
    rmsnorm,
)

HIDDEN = 5120
HEADS = 64
KV_HEADS = 8
HEAD_DIM = 128
FFN = 25600
NORM_EPS = 1e-6
THETA = 5_000_000.0


def bf16_add(a, b):
    return (a.float() + b.float()).to(torch.bfloat16)


def rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def causal_gqa(q, k, v, s):
    # q [S, 64, 128], k/v [S, 8, 128] bf16 -> [S, 64*128] bf16
    scale = 1.0 / (HEAD_DIM ** 0.5)
    out = torch.empty(s, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    qf = q.float().transpose(0, 1)  # [64, S, 128]
    kf = k.float().transpose(0, 1)  # [8, S, 128]
    vf = v.float().transpose(0, 1)
    for h in range(HEADS):
        kvh = h // (HEADS // KV_HEADS)
        logits = torch.matmul(qf[h], kf[kvh].transpose(0, 1)) * scale
        mask = torch.triu(torch.ones(s, s, device=q.device, dtype=torch.bool), diagonal=1)
        logits = logits.masked_fill(mask, float("-inf"))
        p = torch.softmax(logits, dim=-1)
        out[:, h, :] = torch.matmul(p, vf[kvh]).to(torch.bfloat16)
    return out.reshape(s, HEADS * HEAD_DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--layer-limit", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    s = args.tokens
    ids = torch.randint(1000, 150000, (s,), dtype=torch.int32)
    ids.numpy().astype("<u4").tofile(os.path.join(args.out_dir, "ids.bin"))

    st = PartialSafeTensors(args.ckpt)
    embed = st.get("model.embed_tokens.weight")
    x = embed[ids.long()].to(dev)

    positions = torch.arange(s, dtype=torch.float32)
    inv_freq = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    freqs = positions[:, None] * inv_freq[None, :]
    cos = torch.cos(freqs).to(torch.bfloat16).to(dev)
    sin = torch.sin(freqs).to(torch.bfloat16).to(dev)
    cos_full = torch.cat([cos, cos], dim=-1).unsqueeze(1)  # [S,1,128]
    sin_full = torch.cat([sin, sin], dim=-1).unsqueeze(1)

    hmat = regular_hadamard(256).to(dev)
    for i in range(args.layer_limit):
        p = f"model.layers.{i}"
        in_ln = st.get(f"{p}.input_layernorm.weight").to(dev)
        post_ln = st.get(f"{p}.post_attention_layernorm.weight").to(dev)
        qn = st.get(f"{p}.self_attn.q_norm.weight").to(dev)
        kn = st.get(f"{p}.self_attn.k_norm.weight").to(dev)
        qw = st.get(f"{p}.self_attn.q_proj.weight").to(dev)
        qs = st.get(f"{p}.self_attn.q_proj.weight_scale").float().reshape(-1).to(dev)
        kw = st.get(f"{p}.self_attn.k_proj.weight").to(dev)
        ks = st.get(f"{p}.self_attn.k_proj.weight_scale").float().reshape(-1).to(dev)
        vw = st.get(f"{p}.self_attn.v_proj.weight").to(dev)
        vs = st.get(f"{p}.self_attn.v_proj.weight_scale").float().reshape(-1).to(dev)
        ow = st.get(f"{p}.self_attn.o_proj.weight").to(dev)
        os_ = st.get(f"{p}.self_attn.o_proj.weight_scale").float().reshape(-1).to(dev)
        gw = st.get(f"{p}.mlp.gate_proj.weight").to(dev)
        gs = st.get(f"{p}.mlp.gate_proj.weight_scale").float().reshape(-1).to(dev)
        uw = st.get(f"{p}.mlp.up_proj.weight").to(dev)
        us = st.get(f"{p}.mlp.up_proj.weight_scale").float().reshape(-1).to(dev)
        dw = st.get(f"{p}.mlp.down_proj.weight").to(dev)
        ds = st.get(f"{p}.mlp.down_proj.weight_scale").float().reshape(-1).to(dev)

        h = rmsnorm(x, in_ln, NORM_EPS)
        q = int8_linear(h, qw, qs, hmat).reshape(s, HEADS, HEAD_DIM)
        k = int8_linear(h, kw, ks, hmat).reshape(s, KV_HEADS, HEAD_DIM)
        v = int8_linear(h, vw, vs, hmat).reshape(s, KV_HEADS, HEAD_DIM)
        q = rmsnorm(q, qn, NORM_EPS)
        k = rmsnorm(k, kn, NORM_EPS)
        q = q * cos_full + rotate_half(q) * sin_full
        k = k * cos_full + rotate_half(k) * sin_full
        attn = causal_gqa(q, k, v, s)
        o = int8_linear(attn, ow, os_, hmat)
        x = bf16_add(x, o)

        h2 = rmsnorm(x, post_ln, NORM_EPS)
        gate = int8_linear(h2, gw, gs, hmat)
        up = int8_linear(h2, uw, us, hmat)
        mid = F.silu(gate) * up
        down = int8_linear(mid, dw, ds, hmat)
        x = bf16_add(x, down)
        if (i + 1) % 10 == 0:
            print(f"layer {i+1} done", flush=True)

    out = x.to(torch.bfloat16).cpu().contiguous()
    out.view(torch.int16).numpy().view(np.uint16).tofile(
        os.path.join(args.out_dir, "hidden.bin")
    )
    xf = out.float()
    print(
        json.dumps(
            {
                "kind": "ref_te",
                "tokens": s,
                "layers": args.layer_limit,
                "mean": float(xf.mean()),
                "rms": float(xf.pow(2).mean().sqrt()),
                "first": [float(v) for v in xf[0, :4]],
            }
        )
    )


if __name__ == "__main__":
    main()
