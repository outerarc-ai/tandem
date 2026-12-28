#!/usr/bin/env python3
"""Generate Figure 1: Tandem system architecture and request execution flow."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C = {
    "host": "#EEF2F7", "igpu": "#DCEFE3", "npu": "#FBE3CE", "mem": "#E2ECF8",
    "edge": "#4A5568", "text": "#1A202C", "blue": "#2B6CB0", "green": "#2F855A",
    "orange": "#C05621", "gray": "#718096",
}


def box(ax, x, y, w, h, title, body, fc, ec, tfs=8.4, bfs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                linewidth=0.9, edgecolor=ec, facecolor=fc,
                                transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top",
            fontsize=tfs, fontweight="bold", color=C["text"], transform=ax.transAxes)
    if body:
        ax.text(x + w / 2, y + h - 0.075, body, ha="center", va="top",
                fontsize=bfs, color=C["text"], linespacing=1.22, transform=ax.transAxes)


def arrow(ax, p1, p2, color=C["blue"], style="-|>", lw=1.2, ms=9):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms,
                                 linewidth=lw, color=color,
                                 transform=ax.transAxes, shrinkA=1.0, shrinkB=1.0))


fig = plt.figure(figsize=(9.0, 6.0))
gs = fig.add_gridspec(2, 1, height_ratios=[1.08, 0.92], hspace=0.10,
                      left=0.012, right=0.988, top=0.955, bottom=0.02)
axa = fig.add_subplot(gs[0, 0]); axa.axis("off")
axb = fig.add_subplot(gs[1, 0]); axb.axis("off")
for ax in (axa, axb):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

axa.text(0.0, 1.02, "(a) System, memory placement, and engines", fontsize=9.2,
         fontweight="bold", ha="left", va="bottom", transform=axa.transAxes)
axb.text(0.0, 1.02, "(b) One request: execution flow and per-block pipeline", fontsize=9.2,
         fontweight="bold", ha="left", va="bottom", transform=axb.transAxes)

# ---------------- panel (a) ----------------
box(axa, 0.02, 0.79, 0.96, 0.19, "Rust host orchestrator (tandem-cli / tandem-model)",
    "tokenize · 6-step sampling loop (50 DiT blocks) · N-split scheduler\n"
    "async NPU weight packing · stage timing · iGPU-only fallback",
    C["host"], C["edge"], tfs=9.0, bfs=8.0)

row_y, row_h, gap = 0.27, 0.43, 0.035
bw = (0.96 - 3 * gap) / 4
xs = [0.02 + i * (bw + gap) for i in range(4)]
pack_x, mem_x, igpu_x, npu_x = xs
pack_c, mem_c, igpu_c, npu_c = [x + bw / 2 for x in xs]

box(axa, pack_x, row_y, bw, row_h, "Aligned weight pack",
    "48.1 GB total\nDiT 21.0 GB · int8\nTE 27.1 GB · int8\n256B-aligned pack\nmmap + hipHostRegister\nlossless --restore",
    C["mem"], C["blue"], tfs=8.6, bfs=7.8)
box(axa, mem_x, row_y, bw, row_h, "Unified LPDDR5X",
    "128 GB shared\nby CPU / iGPU / NPU\n212–241 GB/s\nXRT userptr shared C",
    C["mem"], C["blue"], tfs=8.6, bfs=7.8)
box(axa, igpu_x, row_y, bw, row_h, "iGPU · RDNA 3.5",
    "40 CU · gfx1151\nint8 GEMM 34.9–36.0 TOPS\n(40.7 peak qkv)\nWMMA attention 29.0 TF\nVAE bf16 · TE int8",
    C["igpu"], C["green"], tfs=8.6, bfs=7.8)
box(axa, npu_x, row_y, bw, row_h, "NPU · XDNA 2",
    "32 AIE (4×8)\nresident-B qkv/fc1\nstreaming-B out/fc2\nraw int32 C\n25.8 TOPS full qkv",
    C["npu"], C["orange"], tfs=8.6, bfs=7.8)

# aligned pack -> unified memory
arrow(axa, (pack_x + bw + 0.003, 0.50), (mem_x - 0.003, 0.50), color=C["blue"])
# host -> memory
arrow(axa, (mem_x + 0.06, 0.79), (mem_x + 0.06, 0.70), color=C["gray"])
# unified memory feeds both engines through a horizontal rail (no diagonal segment)
rail_y = 0.752
axa.plot([mem_x + 0.15, mem_x + 0.15, npu_c], [0.70, rail_y, rail_y],
         color=C["gray"], lw=1.0, transform=axa.transAxes, clip_on=False)
arrow(axa, (igpu_c, rail_y), (igpu_c, 0.70), color=C["blue"])
arrow(axa, (npu_c, rail_y), (npu_c, 0.70), color=C["orange"])

# per-projection detail bracket under the two engines
box(axa, 0.02, 0.0, 0.96, 0.21, "Per projection: one N-split across both engines, one shared output",
    "iGPU: qX × qW_i → int32 acc_i → bf16(acc_i · xs · ws_i)\n"
    "NPU: qX × B_n → raw int32 C_n → shared XRT userptr → iGPU consumer bf16(C_n · xs · ws_n)\n"
    "single fp32 multiply-round in both paths → bit-identical; qkv/fc1/fc2/out NPU N = 7168/9472/1536/1408 at 2K",
    "#FFFFFF", C["edge"], tfs=8.6, bfs=7.2)
yb = 0.245
axa.plot([igpu_c, igpu_c, npu_c, npu_c], [row_y, yb, yb, row_y],
         color=C["gray"], lw=0.9, transform=axa.transAxes, clip_on=False)
arrow(axa, ((igpu_c + npu_c) / 2, yb), ((igpu_c + npu_c) / 2, 0.21), color=C["gray"])

# ---------------- panel (b) ----------------
box(axb, 0.02, 0.46, 0.19, 0.42, "TE encode",
    "50-layer pruned\nQwen3-VL · int8 W8A8\n27.1 GB\n~1.08 s incl. pinning",
    C["igpu"], C["green"], tfs=8.8, bfs=7.6)
box(axb, 0.245, 0.46, 0.43, 0.42, "DiT sampling loop: 6 steps × 50 blocks",
    "", C["mem"], C["blue"], tfs=8.8, bfs=7.6)
# inner block chain
chain = [
    ("qkv", "linear\nN-split"),
    ("attn", "iGPU\nbf16"),
    ("out", "linear\nN-split"),
    ("fc1", "linear\nN-split"),
    ("fc2", "linear\nN-split"),
]
x0, w, cgap = 0.259, 0.066, 0.018
for i, (name, sub) in enumerate(chain):
    x = x0 + i * (w + cgap)
    box(axb, x, 0.585, w, 0.205, name, sub, "#FFFFFF", C["edge"], tfs=8.0, bfs=6.8)
    if i < len(chain) - 1:
        arrow(axb, (x + w + 0.001, 0.6875), (x + w + cgap - 0.001, 0.6875),
              color=C["gray"], lw=0.9, ms=7)
axb.text(0.46, 0.565, "linear: N split iGPU + NPU · raw-int32 drain\nsingle-rounding consumer · attention/elementwise on iGPU",
         ha="center", va="top", fontsize=6.8, color=C["text"], linespacing=1.15, transform=axb.transAxes)

box(axb, 0.705, 0.46, 0.16, 0.42, "VAE decode",
    "fp16 weights\nbf16 compute\nbatch 9\n~1.60 s",
    C["igpu"], C["green"], tfs=8.8, bfs=7.6)
box(axb, 0.895, 0.46, 0.085, 0.42, "PNG",
    "RGB\n+Pillow\ncheck",
    C["host"], C["edge"], tfs=8.8, bfs=7.2)

arrow(axb, (0.21, 0.67), (0.245, 0.67), color=C["gray"])
arrow(axb, (0.675, 0.67), (0.705, 0.67), color=C["gray"])
arrow(axb, (0.865, 0.67), (0.895, 0.67), color=C["gray"])

box(axb, 0.02, 0.02, 0.96, 0.30, "Measured medians (2K performance; 1K–2K matched-latent quality)",
    "Tandem: wall 30.28 s · denoise 26.76 s · VAE 1.60 s     |     SGLang int8: 135.53 s · 35.83 s · 3.67 s\n"
    "speedups: 4.48× wall · 1.34× denoise · 2.29× VAE     |     matched-latent PSNR: 20.64 / 22.10 dB mean at 1K / 2K",
    "#F7FAFC", C["edge"], tfs=8.8, bfs=7.6)

fig.savefig("figures/fig_arch.pdf", bbox_inches="tight", pad_inches=0.04)
fig.savefig("figures/fig_arch.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
print("wrote figures/fig_arch.pdf/.png")
