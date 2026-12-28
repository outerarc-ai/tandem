#!/usr/bin/env python3
"""Generate mechanism figures 2-5: NPU dataflow, dual-engine N-split,
per-block timeline (from the archived profile log), and paired dual ablation."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
C = {
    "host": "#EEF2F7", "igpu": "#DCEFE3", "npu": "#FBE3CE", "mem": "#E2ECF8",
    "edge": "#4A5568", "text": "#1A202C", "blue": "#2B6CB0", "green": "#2F855A",
    "orange": "#C05621", "gray": "#718096", "purple": "#6B46C1", "gold": "#B7791F",
}


def box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=None, tfs=8.2, bfs=7.0):
    ec = ec or C["edge"]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014",
                                linewidth=0.9, edgecolor=ec, facecolor=fc,
                                transform=ax.transAxes, clip_on=False))
    if title:
        ax.text(x + w / 2, y + h - 0.030, title, ha="center", va="top",
                fontsize=tfs, fontweight="bold", color=C["text"], transform=ax.transAxes)
    if body:
        yy = y + h - (0.095 if title else 0.045)
        ax.text(x + w / 2, yy, body, ha="center", va="top", fontsize=bfs,
                color=C["text"], linespacing=1.22, transform=ax.transAxes)


def arrow(ax, p1, p2, color=None, style="-|>", lw=1.2):
    color = color or C["blue"]
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=10,
                                 linewidth=lw, color=color,
                                 transform=ax.transAxes, shrinkA=1.5, shrinkB=1.5))


def new_ax(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.93])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


# ---------------- Figure 2: NPU dataflow ----------------
def fig_npu():
    fig, ax = new_ax(9.0, 4.35)
    ax.text(0.0, 1.015, "NPU int8 dataflow: resident-B vs streaming-B, raw-int32 drain, shared C",
            fontsize=9.6, fontweight="bold", ha="left", va="bottom", transform=ax.transAxes)

    box(ax, 0.01, 0.56, 0.23, 0.32, "A stream (qX)",
        "int8, per-row scale xs\nM = 1280 (1K) / 4352 (2K)\nK = 5376 / 7680 / 15360",
        C["mem"], C["blue"], tfs=8.8, bfs=7.8)
    box(ax, 0.01, 0.20, 0.23, 0.30, "B stream (packed qW)",
        "int8 weights + per-channel ws\nB pool: 354,816 B = 7 slots\npacked 8×8×8 layout",
        C["npu"], C["orange"], tfs=8.8, bfs=7.8)

    # AIE array grid
    box(ax, 0.27, 0.20, 0.34, 0.68, "XDNA 2: 32 AIE (4×8), single context",
        "", C["npu"], C["orange"], tfs=8.8)
    ax.text(0.44, 0.815, "8 columns × 4 rows", ha="center", va="top", fontsize=7.6,
            color=C["text"], transform=ax.transAxes)
    for r in range(4):
        for c in range(8):
            x = 0.295 + c * 0.0395
            y = 0.30 + r * 0.105
            ax.add_patch(plt.Rectangle((x, y), 0.030, 0.080, transform=ax.transAxes,
                                       facecolor="#FDF3E7", edgecolor=C["orange"], linewidth=0.55))
    ax.text(0.44, 0.755, "64 KB L1 per AIE · 512 KB memtile per column\n8×8×8 int8 mmul · kt = 768",
            ha="center", va="top", fontsize=7.6, color=C["text"], transform=ax.transAxes)
    ax.text(0.44, 0.265, "C_DEPTH = 2 · two half-M drains per C buffer",
            ha="center", va="top", fontsize=7.6, color=C["text"], transform=ax.transAxes)

    box(ax, 0.64, 0.54, 0.35, 0.34, "Raw int32 C → shared XRT userptr",
        "C = qX × B (int32 accumulators)\nC_DEPTH = 2; half-M drains\nno bf16 epilogue on NPU",
        "#FFFFFF", C["edge"], tfs=8.8, bfs=7.8)
    box(ax, 0.64, 0.20, 0.35, 0.28, "iGPU consumer → bf16 Y",
        "Y = bf16(acc · xs · ws) in fp32\nsingle multiply-round · arbitrary xs\nsame epilogue as iGPU-only",
        C["igpu"], C["green"], tfs=8.8, bfs=7.8)

    arrow(ax, (0.24, 0.72), (0.27, 0.72), color=C["blue"])
    arrow(ax, (0.24, 0.35), (0.27, 0.35), color=C["orange"])
    arrow(ax, (0.61, 0.68), (0.64, 0.68), color=C["gray"])
    arrow(ax, (0.815, 0.54), (0.815, 0.48), color=C["gray"])

    box(ax, 0.01, 0.02, 0.475, 0.14, "Resident-B (qkv, fc1): K = 5376 → 7 k-tiles",
        "7 k-tiles fit the 7-slot B pool; B stays in memtile for all M rows",
        "#FFFFFF", C["orange"], tfs=8.2, bfs=7.4)
    box(ax, 0.505, 0.02, 0.485, 0.14, "Streaming-B (out, fc2): K padded to 7680 / 15360",
        "10 / 20 k-tiles streamed per k-tile; m_chunk = 1; K padded to 768 multiple",
        "#FFFFFF", C["orange"], tfs=8.2, bfs=7.4)

    fig.savefig(FIG / "fig_npu.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig_npu.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------- Figure 3: dual-engine N-split ----------------
def fig_dual():
    fig, ax = new_ax(9.0, 4.9)
    ax.text(0.0, 1.015, "Dual-engine N-split: one projection, two engines, one bit-exact output",
            fontsize=9.0, fontweight="bold", ha="left", va="bottom", transform=ax.transAxes)

    box(ax, 0.01, 0.75, 0.22, 0.17, "Activation X (bf16)",
        "M × K, per-row xs", C["mem"], C["blue"], tfs=8.2, bfs=7.2)
    box(ax, 0.27, 0.75, 0.23, 0.17, "qX (int8) + xs",
        "256-way rotate + quantize", "#FFFFFF", C["edge"], tfs=8.2, bfs=7.2)
    box(ax, 0.56, 0.75, 0.43, 0.17, "Weights qW (int8)",
        "K × N; per-channel ws; split N_i (iGPU) + N_n (NPU)", C["npu"], C["orange"], tfs=8.2, bfs=7.2)
    arrow(ax, (0.23, 0.835), (0.27, 0.835))

    box(ax, 0.18, 0.63, 0.66, 0.075, "",
        "N split: qX and qW_i → iGPU lane; qX and packed B_n → NPU lane",
        "#F7FAFC", C["edge"], tfs=7.6, bfs=7.2)
    arrow(ax, (0.385, 0.75), (0.385, 0.705), color=C["blue"])
    arrow(ax, (0.70, 0.75), (0.70, 0.705), color=C["orange"])
    arrow(ax, (0.33, 0.63), (0.33, 0.60), color=C["green"])
    arrow(ax, (0.68, 0.63), (0.68, 0.60), color=C["orange"])

    box(ax, 0.01, 0.37, 0.47, 0.23, "iGPU lane (N_i columns)",
        "int8 GEMM qX × qW_i → int32 acc_i\nepilogue bf16(acc_i · xs · ws_i) in fp32\nsingle multiply-round",
        C["igpu"], C["green"], tfs=8.6, bfs=7.8)
    box(ax, 0.52, 0.37, 0.47, 0.23, "NPU lane (N_n columns)",
        "qX × packed B_n → raw int32 C_n\nC_DEPTH = 2, two half-M drains\nshared XRT userptr → iGPU consumer bf16(C_n · xs · ws_n)",
        C["npu"], C["orange"], tfs=8.6, bfs=7.8)

    box(ax, 0.20, 0.16, 0.60, 0.13, "Output Y = [Y_i | Y_n] (bf16)",
        "N-concatenation; no cross-engine reduction",
        "#FFFFFF", C["edge"], tfs=8.6, bfs=7.8)
    arrow(ax, (0.245, 0.37), (0.32, 0.29), color=C["green"])
    arrow(ax, (0.755, 0.37), (0.68, 0.29), color=C["orange"])

    box(ax, 0.01, 0.01, 0.98, 0.09, "",
        "bit-identical to iGPU-only: dual-check 0 mismatch on qkv/fc1/fc2/out M=512; end-to-end MD5 identical; arbitrary xs (no power-of-two restriction)",
        "#F7FAFC", C["edge"], tfs=7.6, bfs=7.2)

    fig.savefig(FIG / "fig_dual.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig_dual.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------- Figure 4: per-block timeline ----------------
def parse_profile():
    txt = (ROOT / "headline_raw" / "tandem_lh_2k_profile.log").read_text()
    prof = json.loads(re.search(r"profile_ms (\{.*\})", txt).group(1))
    den = float(re.search(r"denoise done in ([0-9.]+)s", txt).group(1))
    return prof, den


def fig_timeline():
    prof, den = parse_profile()
    inst = 300  # 50 blocks × 6 steps
    order = [
        ("gate_mod1", "elementwise"), ("int8_qkv", "linear"), ("qk_norm_rope", "elementwise"),
        ("attention", "attention"), ("rotq_attn", "elementwise"), ("int8_out", "linear"),
        ("gate_mod2", "elementwise"), ("int8_fc1", "linear"), ("silu_rotq", "elementwise"),
        ("int8_fc2", "linear"),
    ]
    labels, vals, kinds = [], [], []
    split = {
        "int8_qkv": "iGPU 14336 + NPU 7168",
        "int8_out": "iGPU 3968 + NPU 1408",
        "int8_fc1": "iGPU 19200 + NPU 9472",
        "int8_fc2": "iGPU 3840 + NPU 1536",
    }
    pretty = {
        "gate_mod1": "gate_mod1", "int8_qkv": "qkv", "qk_norm_rope": "qk_norm+RoPE",
        "attention": "attention", "rotq_attn": "rotq_attn", "int8_out": "out",
        "gate_mod2": "gate_mod2", "int8_fc1": "fc1", "silu_rotq": "silu+rotq", "int8_fc2": "fc2",
    }
    for k, kind in order:
        labels.append(pretty[k] + (f"  ({split[k]})" if k in split else ""))
        vals.append(prof[k] / inst)
        kinds.append(kind)
    resid = den * 1000 / inst - sum(prof.values()) / inst
    labels.append("launch/sync residual"); vals.append(resid); kinds.append("other")

    colors = {"linear": "#2B6CB0", "attention": C["purple"], "elementwise": C["gold"], "other": C["gray"]}
    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    y = list(range(len(labels)))[::-1]
    ax.barh(y, vals, color=[colors[k] for k in kinds], height=0.68,
            edgecolor="white", linewidth=0.6)
    for yy, v, k in zip(y, vals, kinds):
        ax.text(v + 0.35, yy, f"{v:.2f} ms" + (" (iGPU+NPU)" if k == "linear" else ""),
                va="center", fontsize=7.6, color=C["text"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Measured time per block instance (ms; 300 instances = 50 blocks × 6 steps)", fontsize=8.2)
    ax.set_xlim(0, 31.5)
    ax.tick_params(axis="x", labelsize=7.8)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=colors[k], label=l) for k, l in
               [("linear", "linear (iGPU+NPU)"), ("attention", "attention (iGPU)"),
                ("elementwise", "elementwise (iGPU)"), ("other", "launch/sync residual")]]
    ax.legend(handles=handles, loc="lower right", fontsize=7.4, frameon=False)
    total = sum(vals)
    ax.set_title(f"Per-block execution sequence and measured time (2K, one profiled run)\n"
                 f"{total:.1f} ms/block → ×50 blocks = {total*50/1000:.2f} s/step → ×6 steps = {total*50*6/1000:.2f} s denoise",
                 fontsize=9.4, fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_timeline.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig_timeline.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------- Figure 5: paired dual ablation ----------------
def fig_ablation():
    data = {
        "1024²": {"wall": (10.66, 9.13), "denoise": (8.84, 6.95)},
        "2048²": {"wall": (37.23, 30.84), "denoise": (34.08, 27.10)},
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.25))
    for ax, metric, title in zip(axes, ("wall", "denoise"), ("Cold-start wall time", "Denoise time")):
        xs = [0, 1]
        ig = [data[k][metric][0] for k in data]
        du = [data[k][metric][1] for k in data]
        w = 0.34
        b1 = ax.bar([x - w / 2 for x in xs], ig, width=w, color="#A0AEC0", label="iGPU-only")
        b2 = ax.bar([x + w / 2 for x in xs], du, width=w, color="#2B6CB0", label="Dual (iGPU+NPU)")
        for x, a, b in zip(xs, ig, du):
            ax.text(x - w / 2, a + max(ig) * 0.02, f"{a:.2f}", ha="center", va="bottom", fontsize=7.8)
            ax.text(x + w / 2, b + max(ig) * 0.02, f"{b:.2f}", ha="center", va="bottom", fontsize=7.8)
            ax.text(x, max(a, b) + max(ig) * 0.13, f"{a/b:.2f}×", ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color=C["blue"])
        ax.set_xticks(xs); ax.set_xticklabels(list(data.keys()), fontsize=8.2)
        ax.set_ylabel("seconds", fontsize=8.2)
        ax.set_title(title, fontsize=9.4, fontweight="bold")
        ax.tick_params(axis="y", labelsize=7.8)
        ax.set_ylim(0, max(ig) * 1.22)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7.6, frameon=False, loc="upper left")
    fig.suptitle("Dual-engine gain (paired 3-run ablation; all outputs share MD5)",
                 fontsize=9.8, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig_ablation.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "fig_ablation.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    fig_npu()
    fig_dual()
    fig_timeline()
    fig_ablation()
    print("wrote fig_npu, fig_dual, fig_timeline, fig_ablation")
