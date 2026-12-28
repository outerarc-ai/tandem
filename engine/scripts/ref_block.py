#!/usr/bin/env python3
"""PyTorch reference for one MiniMax-H3 DiT block (Comfy pruned int8 checkpoint).

Generates deterministic inputs (same files consumed by `tandem block-check`) and
computes the block forward on GPU with bf16 eager semantics:

  h = bf16(rmsnorm(x) * (1 + scale_msa) + shift_msa)   # AdaLN curve fp32
  qkv = convrot_int8_linear(h) -> q,k,v
  q,k = rmsnorm_head(q,k) -> RoPE(bf16) -> packed attention (f32 softmax)
  x = bf16(x + gate_msa * out_proj(attn))
  h = bf16(rmsnorm(x) * (1 + scale_mlp) + shift_mlp)
  x = bf16(x + gate_mlp * fc2(silu(gate) * up))

Reads tensors directly by safetensors data_offsets so it also works on a
partially downloaded `.incomplete` checkpoint as long as the needed ranges
are present.

Usage:
  python3 ref_block.py --ckpt <comfy.safetensors[.incomplete]> --block 0 \
      --rows 256 --out-dir <dir> [--inv-freq-file <f32[16]>] [--t 0.251]
Writes <dir>/inputs/{x.bin,adaln.bin,positions.bin,indices.bin} and
<dir>/ref_out.bin (bf16 bits, [rows, 5376]).
"""
import argparse
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F

HIDDEN = 5376
NUM_HEADS = 56
HEAD_DIM = 128
INNER = NUM_HEADS * HEAD_DIM
FFN = 14336
NORM_EPS = 1e-5
QK_NORM_EPS = 1e-5


class PartialSafeTensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n

    def get(self, name):
        meta = self.header[name]
        a, b = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + a)
            raw = f.read(b - a)
        if len(raw) != b - a:
            raise IOError(f"{name} range [{a},{b}) not fully downloaded")
        dtype, shape = meta["dtype"], meta["shape"]
        if dtype == "I8":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.int8).copy())
        elif dtype == "F32":
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
        elif dtype == "BF16":
            u = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy())
            t = u.view(torch.bfloat16)
        elif dtype == "F16":
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy())
        elif dtype == "U8":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
        else:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        return t.reshape(shape)


def regular_hadamard(group: int = 256) -> torch.Tensor:
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
    )
    h = h4
    while h.shape[0] < group:
        h = torch.kron(h, h4)
    return (h / math.sqrt(group)).contiguous()


def int8_linear(x_bf16, qw, ws, hmat):
    """convrot int8 linear: rotate (regular H) + per-row quant + int8 matmul."""
    s, k = x_bf16.shape
    xf = x_bf16.float().reshape(s, k // 256, 256)
    xr = torch.matmul(xf, hmat).reshape(s, k)
    amax = xr.abs().amax(dim=1)
    xs = amax.clamp_min(1e-6) * (1.0 / 127.0)
    v = xr * (1.0 / xs)[:, None]
    qx = torch.where(v >= 0, torch.floor(v + 0.5), torch.ceil(v - 0.5))
    qx = qx.clamp_(-127.0, 127.0).to(torch.int8)
    acc = torch._int_mm(qx, qw.t().contiguous())
    y = acc.float() * xs[:, None] * ws[None, :]
    return y.to(torch.bfloat16)


def rmsnorm(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def modulate_rmsnorm(x, norm_w, shift, scale, idx, eps):
    h = rmsnorm(x, norm_w, eps)
    sh = shift.index_select(0, idx)
    sc = scale.index_select(0, idx)
    return (h.float() * (1.0 + sc) + sh).to(torch.bfloat16)


def gate_residual(x, gate, other, idx):
    g = gate.index_select(0, idx)
    return (x.float() + g * other.float()).to(torch.bfloat16)


def rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def build_rope_cache(positions, inv_freq):
    pos = positions.float()
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [S, 3, 16]
    freqs = torch.cat([per_axis[:, 0], per_axis[:, 1], per_axis[:, 2]], dim=-1)
    cos_h = torch.cos(freqs).to(torch.bfloat16)
    sin_h = torch.sin(freqs).to(torch.bfloat16)
    return torch.cat([cos_h, sin_h], dim=-1)


def apply_rope(x, cache):
    cos_h = cache[:, :48].unsqueeze(1)
    sin_h = cache[:, 48:].unsqueeze(1)
    cos = torch.cat([cos_h, cos_h], dim=-1)
    sin = torch.cat([sin_h, sin_h], dim=-1)
    x_rot = x[..., :96]
    out_rot = x_rot * cos + rotate_half(x_rot) * sin
    return torch.cat([out_rot, x[..., 96:]], dim=-1)


def packed_attention(q, k, v, cu):
    s = q.shape[0]
    out = torch.empty(s, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    for d in range(len(cu) - 1):
        a, b = int(cu[d]), int(cu[d + 1])
        if b <= a:
            continue
        qf = q[a:b].float().transpose(0, 1)
        kf = k[a:b].float().transpose(0, 1)
        vf = v[a:b].float().transpose(0, 1)
        logits = torch.matmul(qf, kf.transpose(1, 2)) * scale
        p = torch.softmax(logits, dim=-1)
        o = torch.matmul(p, vf).transpose(0, 1).to(torch.bfloat16)
        out[a:b] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--text-len", type=int, default=16)
    ap.add_argument("--t", type=float, default=0.251)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--inv-freq-file", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(args.seed)
    rows = args.rows
    text_len = args.text_len
    img_rows = rows - text_len - 16
    used = text_len + img_rows
    cu = [0, used, rows]

    in_dir = os.path.join(args.out_dir, "inputs")
    os.makedirs(in_dir, exist_ok=True)

    x = (torch.randn(rows, HIDDEN, device=dev) * 0.5).to(torch.bfloat16)
    indices = torch.zeros(rows, dtype=torch.uint8)
    indices[:text_len] = 1
    positions = torch.zeros(rows, 3, dtype=torch.float64)
    for i in range(text_len):
        positions[i, 0] = float(i)
    pw = 16
    for r in range(img_rows):
        rr = r // pw
        cc = r % pw
        positions[text_len + r, 0] = float(text_len)
        positions[text_len + r, 1] = rr * 0.5
        positions[text_len + r, 2] = cc * 0.5

    st = PartialSafeTensors(args.ckpt)
    adaln_table = st.get("adaln_t_table").float()
    if args.inv_freq_file:
        inv_freq = torch.from_numpy(
            np.fromfile(args.inv_freq_file, dtype="<f4").copy()
        ).float()
    else:
        inv_freq = st.get("rope.inv_freq").float()
    p = f"blocks.{args.block}"
    norm1 = st.get(f"{p}.norm1.weight").to(dev)
    norm2 = st.get(f"{p}.norm2.weight").to(dev)
    q_norm = st.get(f"{p}.attn.q_norm.weight").to(dev)
    k_norm = st.get(f"{p}.attn.k_norm.weight").to(dev)
    qkv_w = st.get(f"{p}.attn.qkv_proj.weight").to(dev)
    qkv_s = st.get(f"{p}.attn.qkv_proj.weight_scale").float().reshape(-1).to(dev)
    out_w = st.get(f"{p}.attn.out_proj.weight").to(dev)
    out_s = st.get(f"{p}.attn.out_proj.weight_scale").float().reshape(-1).to(dev)
    fc1_w = st.get(f"{p}.mlp.fc1.weight").to(dev)
    fc1_s = st.get(f"{p}.mlp.fc1.weight_scale").float().reshape(-1).to(dev)
    fc2_w = st.get(f"{p}.mlp.fc2.weight").to(dev)
    fc2_s = st.get(f"{p}.mlp.fc2.weight_scale").float().reshape(-1).to(dev)
    adaln_w = st.get(f"{p}.adaln_proj.linear.weight").float().to(dev)
    adaln_b = st.get(f"{p}.adaln_proj.linear.bias").float().to(dev)

    grid = adaln_table.shape[0]
    pos = min(max(args.t, 0.0), 1.0) * (grid - 1)
    lower = min(int(math.floor(pos)), grid - 2)
    frac = pos - lower
    adaln_in = adaln_table[lower] + frac * (adaln_table[lower + 1] - adaln_table[lower])
    adaln_in = adaln_in.reshape(1, 8).to(dev)

    x.cpu().contiguous().view(torch.int16).numpy().view(np.uint16).tofile(
        os.path.join(in_dir, "x.bin")
    )
    adaln_in.cpu().float().numpy().astype("<f4").tofile(os.path.join(in_dir, "adaln.bin"))
    positions.numpy().astype("<f8").tofile(os.path.join(in_dir, "positions.bin"))
    indices.numpy().astype(np.uint8).tofile(os.path.join(in_dir, "indices.bin"))

    hmat = regular_hadamard(256).to(dev)
    idx = indices.to(torch.long).to(dev)
    adaln_out = F.linear(adaln_in, adaln_w, adaln_b)
    params = adaln_out.view(3, 6, HIDDEN)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        params[:, i, :] for i in range(6)
    )

    h = modulate_rmsnorm(x, norm1, shift_msa, scale_msa, idx, NORM_EPS)
    qkv = int8_linear(h, qkv_w, qkv_s, hmat)
    q, k, v = qkv.split(INNER, dim=-1)
    q = q.reshape(rows, NUM_HEADS, HEAD_DIM)
    k = k.reshape(rows, NUM_HEADS, HEAD_DIM)
    v = v.reshape(rows, NUM_HEADS, HEAD_DIM)
    q = rmsnorm(q, q_norm, QK_NORM_EPS)
    k = rmsnorm(k, k_norm, QK_NORM_EPS)
    cache = build_rope_cache(positions.to(dev), inv_freq.to(dev))
    q = apply_rope(q, cache)
    k = apply_rope(k, cache)
    attn = packed_attention(q, k, v, cu).reshape(rows, INNER)
    out = int8_linear(attn, out_w, out_s, hmat)
    x1 = gate_residual(x, gate_msa, out, idx)

    h2 = modulate_rmsnorm(x1, norm2, shift_mlp, scale_mlp, idx, NORM_EPS)
    hidden = int8_linear(h2, fc1_w, fc1_s, hmat)
    gate, up = hidden.chunk(2, dim=-1)
    mid = F.silu(gate) * up
    mlp = int8_linear(mid, fc2_w, fc2_s, hmat)
    x2 = gate_residual(x1, gate_mlp, mlp, idx)

    out_cpu = x2.to(torch.bfloat16).cpu().contiguous()
    out_cpu.view(torch.int16).numpy().view(np.uint16).tofile(
        os.path.join(args.out_dir, "ref_out.bin")
    )
    xf = out_cpu.float()
    print(
        json.dumps(
            {
                "kind": "ref_block",
                "block": args.block,
                "rows": rows,
                "cu": cu,
                "mean": float(xf.mean()),
                "rms": float(xf.pow(2).mean().sqrt()),
                "maxabs": float(xf.abs().max()),
                "first": [float(v) for v in xf[0, :4]],
            }
        )
    )


if __name__ == "__main__":
    main()
