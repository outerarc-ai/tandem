#!/usr/bin/env python3
"""Generate reference vectors for tandem-core (regular-Hadamard ConvRot format).

Runs locally with torch/numpy. Mirrors the reference implementation:
- regular Hadamard H_256 = h4 kron recursion / 16 (the Comfy serialized basis)
- weight quant: rotate then per-output-channel absmax/127 (divide form)
- activation quant: rotate then per-row max(amax,1e-6)/127 (multiply by inv)
- NPU packed B: verbatim copy of npu/iron_i8/op.py::pack_b_i8_ws
"""
import math
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent.parent / "testdata"
OUT.mkdir(parents=True, exist_ok=True)

G = 256


def hadamard(group: int) -> torch.Tensor:
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
    )
    h = h4
    while h.shape[0] < group:
        h = torch.kron(h, h4)
    return h / math.sqrt(group)


def pack_b_i8_ws(W_nk, weight_scale, k_tile, n_tile, s, t, ct_k):
    w = np.ascontiguousarray(W_nk, dtype=np.int8)
    N, K = w.shape
    ws = np.ascontiguousarray(weight_scale, dtype=np.float32).reshape(-1)
    assert ws.size == N
    assert K % k_tile == 0 and N % n_tile == 0
    ct_k = int(ct_k)
    n_blocks = N // n_tile
    k_iters = K // k_tile
    kb = k_tile // ct_k
    col_a = ct_k // s
    b = w.T
    blocked = b.reshape(k_iters, kb, col_a, s, n_blocks, n_tile // t, t)
    chunked = np.ascontiguousarray(
        blocked.transpose(4, 0, 1, 5, 2, 3, 6)
    ).reshape(n_blocks, k_iters, kb, ct_k * n_tile)
    ws_bytes = ws.astype("<f4").view(np.uint8).reshape(n_blocks, 1, 1, n_tile * 4)
    out = np.empty(
        (n_blocks, k_iters, kb, ct_k * n_tile + n_tile * 4), dtype=np.uint8
    )
    out[..., : ct_k * n_tile] = chunked.view(np.uint8)
    out[..., ct_k * n_tile :] = ws_bytes
    return out.reshape(-1)


def main() -> None:
    rng = torch.Generator().manual_seed(1234)
    N, K = 128, 512
    M = 8
    w = (torch.randn(N, K, generator=rng) * 0.02).to(torch.bfloat16)
    x = torch.randn(M, K, generator=rng).to(torch.bfloat16)
    h = hadamard(G)

    wr = torch.matmul(w.float().reshape(N, K // G, G), h).reshape(N, K)
    ws = (wr.abs().amax(dim=1).clamp_min(1e-8) / 127.0).to(torch.float32)
    v = wr / ws[:, None]
    qw = torch.where(v >= 0, torch.floor(v + 0.5), torch.ceil(v - 0.5))
    qw = qw.clamp_(-127.0, 127.0).to(torch.int8)

    xr = torch.matmul(x.float().reshape(M, K // G, G), h).reshape(M, K)
    xs = (xr.abs().amax(dim=1).clamp_min(1e-6) * (1.0 / 127.0)).to(torch.float32)
    vx = xr * (1.0 / xs)[:, None]
    qx = torch.where(vx >= 0, torch.floor(vx + 0.5), torch.ceil(vx - 0.5))
    qx = qx.clamp_(-127.0, 127.0).to(torch.int8)

    packed = pack_b_i8_ws(qw.numpy(), ws.numpy(), 256, 64, 8, 8, 128)

    def save_bf16(name: str, t: torch.Tensor) -> None:
        u16 = t.contiguous().view(torch.int16).numpy().view(np.uint16)
        u16.tofile(OUT / name)

    save_bf16("w_bf16.bin", w)
    save_bf16("x_bf16.bin", x)
    qw.numpy().astype(np.int8).tofile(OUT / "w_q.bin")
    ws.numpy().astype("<f4").tofile(OUT / "w_ws.bin")
    qx.numpy().astype(np.int8).tofile(OUT / "x_q.bin")
    xs.numpy().astype("<f4").tofile(OUT / "x_xs.bin")
    packed.tofile(OUT / "packed_b.bin")
    print(
        "wrote",
        OUT,
        "packed_bytes",
        packed.size,
        "ws[:3]",
        ws[:3].tolist(),
        "xs[:3]",
        xs[:3].tolist(),
    )


if __name__ == "__main__":
    main()
