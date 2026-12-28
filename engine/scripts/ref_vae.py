#!/usr/bin/env python3
"""PyTorch reference for the MiniMax-H3-Image ViT VAE decoder (bf16 decode).

Mirrors `tandem vae-decode`: raw latent [24, H, W] f32 -> post_quant_conv (1x1) ->
ViT2DDecoder (patch 16, register 4 + cls 1, 24 blocks, 2D RoPE on 32/64 dims)
-> LayerNorm + proj_out -> ImageNet denorm + clamp. Includes the reference
tiled decode + blending (tile 256 px, min overlap 64 px, ratio 16).

Usage:
  python3 ref_vae.py --vae <vae.safetensors> --out-dir <dir> \
      --latent-h 4 --latent-w 4 [--seed 1234] [--inputs <existing latent.bin>]
Writes inputs/latent.bin (unless --inputs given) and ref_pixels.bin
(f32 [3, H*16, W*16]).
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

DIM = 1024
HEADS = 16
HEAD_DIM = 64
FFN = 4096
LAYERS = 24
CH = 24
PATCH = 16
EPS = 1e-5
MEAN = torch.tensor([0.485, 0.456, 0.406])
STD = torch.tensor([0.229, 0.224, 0.225])


def rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def token_coords(h, w, dev):
    def axis(dim):
        c = torch.arange(0.5, dim, dtype=torch.bfloat16, device=dev)
        c = c / dim
        return 2.0 * c - 1.0
    hs = axis(h)
    ws = axis(w)
    grid = torch.stack(torch.meshgrid(hs, ws, indexing="ij"), dim=-1)
    return grid.reshape(h * w, 2)


def build_rope(coords_bf16):
    inv_freq = 1.0 / 100.0 ** torch.arange(0, 1, 4.0 / 32.0, dtype=torch.float32, device=coords_bf16.device)
    angles = 2.0 * math.pi * coords_bf16[:, :, None].float() * inv_freq[None, None, :]
    angles = angles.flatten(1, 2)
    angles = angles.tile(2)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)
    return cos.unsqueeze(1), sin.unsqueeze(1)


def split_tiles(input_len, tile_size, overlap_min, ratio):
    if tile_size >= input_len:
        return [0], [input_len], []
    n = math.ceil(input_len / tile_size)
    while True:
        overlaps = [overlap_min] * (n - 1)
        remaining = tile_size * n - sum(overlaps) - input_len
        if remaining < 0:
            n += 1
        else:
            break
    units = remaining // ratio
    for i in range(units):
        overlaps[i % (n - 1)] += ratio
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n, overlaps


class Decoder:
    def __init__(self, vae_path, dev):
        self.dev = dev
        with safe_open(vae_path, framework="pt", device="cpu") as f:
            T = lambda name: f.get_tensor(name).to(device=dev, dtype=torch.bfloat16)
            self.pq_w = T("post_quant_conv.weight")
            self.pq_b = T("post_quant_conv.bias")
            self.xe_w = T("decoder.x_embedder.weight")
            self.xe_b = T("decoder.x_embedder.bias")
            self.reg = T("decoder.register_tokens")
            self.blocks = []
            for i in range(LAYERS):
                p = f"decoder.transformer_blocks.{i}"
                self.blocks.append({
                    "norm1": T(f"{p}.norm1.weight"),
                    "norm2": T(f"{p}.norm2.weight"),
                    "scale1": T(f"{p}.scale1"),
                    "scale2": T(f"{p}.scale2"),
                    "qkv_w": T(f"{p}.attn.to_qkv.weight"),
                    "qkv_b": T(f"{p}.attn.to_qkv.bias"),
                    "out_w": T(f"{p}.attn.to_out.weight"),
                    "out_b": T(f"{p}.attn.to_out.bias"),
                    "w1_w": T(f"{p}.ff.w1.weight"),
                    "w1_b": T(f"{p}.ff.w1.bias"),
                    "w2_w": T(f"{p}.ff.w2.weight"),
                    "w2_b": T(f"{p}.ff.w2.bias"),
                })
            self.no_w = T("decoder.norm_out.weight")
            self.no_b = T("decoder.norm_out.bias")
            self.po_w = T("decoder.proj_out.weight")
            self.po_b = T("decoder.proj_out.bias")

    @torch.no_grad()
    def decode_tile(self, z, lh, lw):
        """z: [1,24,lh,lw] f32 raw -> pixels [1,3,lh*16,lw*16] f32 in [0,1]."""
        dev = self.dev
        zb = z.to(torch.bfloat16)
        zb = F.conv2d(zb, self.pq_w, self.pq_b)
        x = zb.permute(0, 2, 3, 1).reshape(1, lh * lw, CH).contiguous()
        x = F.linear(x, self.xe_w, self.xe_b)
        n_img = lh * lw
        s = n_img + 5
        x = torch.cat([x, self.reg, torch.zeros(1, 1, DIM, device=dev, dtype=torch.bfloat16)], dim=1)
        coords = token_coords(lh, lw, dev)
        coords = torch.cat([coords, torch.zeros(5, 2, device=dev, dtype=torch.bfloat16)], dim=0)
        cos, sin = build_rope(coords)
        for blk in self.blocks:
            h = F.rms_norm(x, (DIM,), blk["norm1"], EPS)
            qkv = F.linear(h, blk["qkv_w"], blk["qkv_b"]).view(1, s, HEADS, 3 * HEAD_DIM)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = F.rms_norm(q, (HEAD_DIM,), None, EPS)
            k = F.rms_norm(k, (HEAD_DIM,), None, EPS)
            def rope(t):
                t_rot, t_pass = t[..., :32], t[..., 32:]
                scaled = t_rot * cos + rotate_half(t_rot) * sin
                return torch.cat([scaled, t_pass], dim=-1)
            q = rope(q)
            k = rope(k)
            qh = q.transpose(1, 2).float()
            kh = k.transpose(1, 2).float()
            vh = v.transpose(1, 2).float()
            logits = torch.matmul(qh, kh.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
            p = torch.softmax(logits, dim=-1)
            attn = torch.matmul(p, vh).transpose(1, 2).to(torch.bfloat16).reshape(1, s, DIM)
            o = F.linear(attn, blk["out_w"], blk["out_b"])
            x = x + o * blk["scale1"]
            h2 = F.rms_norm(x, (DIM,), blk["norm2"], EPS)
            h1 = F.linear(h2, blk["w1_w"], blk["w1_b"])
            gate, up = h1.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            ff = F.linear(mid, blk["w2_w"], blk["w2_b"])
            x = x + ff * blk["scale2"]
        h = F.layer_norm(x, (DIM,), self.no_w, self.no_b, EPS)
        out = F.linear(h[:, :n_img, :], self.po_w, self.po_b)
        tokens = out.reshape(n_img, 3, PATCH, PATCH).reshape(lh, lw, 3, PATCH, PATCH)
        pixels = tokens.permute(2, 0, 3, 1, 4).reshape(3, lh * PATCH, lw * PATCH).float()
        mean = MEAN.to(dev)[:, None, None]
        std = STD.to(dev)[:, None, None]
        pixels = ((pixels.to(torch.bfloat16) - (-mean / std)) / (1.0 / std)).clamp(0, 1).float()
        return pixels

    def blend(self, a, b, blend_extent, dim):
        nd = a.ndim
        d = dim % nd
        be = min(a.shape[d], b.shape[d], blend_extent)
        pos = torch.arange(be, device=b.device, dtype=b.dtype)
        wa = (1 - pos / be)
        wb = (pos / be)
        shape = [1] * nd
        shape[d] = be
        wa = wa.view(shape)
        wb = wb.view(shape)
        a_ov = a.narrow(d, a.shape[d] - be, be)
        b_ov = b.narrow(d, 0, be)
        blended = a_ov * wa + b_ov * wb
        rest = b.narrow(d, be, b.shape[d] - be)
        return torch.cat([blended, rest], dim=d)

    @torch.no_grad()
    def decode_tiled(self, z, lh, lw):
        tile_size, overlap_min, ratio = 256, 64, 16
        height, width = lh * ratio, lw * ratio
        ys, yl, yov = split_tiles(height, tile_size, overlap_min, ratio)
        xs, xl, xov = split_tiles(width, tile_size, overlap_min, ratio)
        rows = []
        for i in range(len(ys)):
            row = []
            for j in range(len(xs)):
                i_pos, i_len = ys[i] // ratio, yl[i] // ratio
                j_pos, j_len = xs[j] // ratio, xl[j] // ratio
                tile = z[:, :, i_pos:i_pos + i_len, j_pos:j_pos + j_len]
                row.append(self.decode_tile(tile, i_len, j_len))
            rows.append(row)
        out_h = sum(row[0].shape[-2] - (yov[i] if i < len(rows) - 1 else 0) for i, row in enumerate(rows))
        out_w = sum(t.shape[-1] - (xov[j] if j < len(rows[0]) - 1 else 0) for j, t in enumerate(rows[0]))
        out = torch.empty(3, out_h, out_w, device=self.dev)
        y_off = 0
        for i, row in enumerate(rows):
            row_h = row[0].shape[-2] - (yov[i] if i < len(rows) - 1 else 0)
            x_off = 0
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend(rows[i - 1][j], tile, yov[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(row[j - 1], tile, xov[j - 1], dim=-1)
                if i < len(rows) - 1:
                    tile = tile[..., :-yov[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, :-xov[j]]
                out[:, y_off:y_off + tile.shape[-2], x_off:x_off + tile.shape[-1]] = tile
                x_off += tile.shape[-1]
            y_off += row_h
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--latent-h", type=int, default=4)
    ap.add_argument("--latent-w", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--inputs", default=None)
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(args.seed)
    lh, lw = args.latent_h, args.latent_w
    in_dir = os.path.join(args.out_dir, "inputs")
    os.makedirs(in_dir, exist_ok=True)
    if args.inputs:
        raw = np.fromfile(args.inputs, dtype="<f4")
        z = torch.from_numpy(raw.copy()).reshape(1, CH, lh, lw).to(dev)
    else:
        z = torch.randn(1, CH, lh, lw, device=dev, dtype=torch.float32) * 0.5
        z.cpu().numpy().astype("<f4").tofile(os.path.join(in_dir, "latent.bin"))
    dec = Decoder(args.vae, dev)
    pixels = dec.decode_tiled(z, lh, lw)
    arr = pixels.cpu().numpy().astype("<f4")
    arr.tofile(os.path.join(args.out_dir, "ref_pixels.bin"))
    print(json.dumps({"kind": "ref_vae", "latent_h": lh, "latent_w": lw, "pixels": int(arr.size),
                      "mean": float(arr.mean()), "rms": float(np.sqrt((arr ** 2).mean()))}))


if __name__ == "__main__":
    main()
