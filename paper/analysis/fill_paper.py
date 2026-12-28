#!/usr/bin/env python3
"""Fill main.tex placeholders from summary.json/quality.json/cross results."""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.abspath(os.path.join(HERE, ".."))


def fmt(x, nd=2):
    if x is None:
        return "--"
    return f"{x:.{nd}f}"


def esc(s):
    return s.replace("_", r"\_")


def main():
    summary = json.load(open(os.path.join(PD, "analysis", "summary.json"), encoding="utf-8"))
    quality = {}
    qp = os.path.join(PD, "quality.json")
    if os.path.exists(qp):
        quality = json.load(open(qp, encoding="utf-8"))
    s = summary.get("h3", {})
    g = summary.get("sglang", {})
    sub = summary.get("subset", {})
    reps = {}
    for w in (1024, 2048):
        hw = s.get(str(w), {})
        reps[f"@@H3-{w}-WALL@@"] = fmt(hw.get("wall_median"))
        reps[f"@@H3-{w}-WALL-MEAN@@"] = fmt(hw.get("wall_mean"))
        reps[f"@@H3-{w}-DEN@@"] = fmt(hw.get("denoise_median"))
        reps[f"@@H3-{w}-DEN-MEAN@@"] = fmt(hw.get("denoise_mean"))
        reps[f"@@H3-{w}-VAE@@"] = fmt(hw.get("vae_median"))
        reps[f"@@H3-{w}-TE@@"] = fmt(hw.get("te_median"))
        reps[f"@@H3-{w}-DITLOAD@@"] = fmt(hw.get("dit_load_median"))
        hs = sub.get(str(w), {}).get("h3", {})
        gs = sub.get(str(w), {}).get("sglang", {})
        reps[f"@@H3-SUB-{w}-WALL@@"] = fmt(hs.get("wall_median"))
        reps[f"@@H3-SUB-{w}-DEN@@"] = fmt(hs.get("denoise_median"))
        reps[f"@@H3-SUB-{w}-VAE@@"] = fmt(hs.get("vae_median"))
        reps[f"@@H3-SUB-{w}-GEN@@"] = fmt(hs.get("total_median"))
        reps[f"@@H3-SUB-{w}-TE@@"] = fmt(hs.get("te_median"))
        reps[f"@@SGL-SUB-{w}-WALL@@"] = fmt(gs.get("wall_median"))
        reps[f"@@SGL-SUB-{w}-DEN@@"] = fmt(gs.get("denoise_median"))
        reps[f"@@SGL-SUB-{w}-VAE@@"] = fmt(gs.get("vae_median"))
        reps[f"@@SGL-SUB-{w}-GEN@@"] = fmt(gs.get("generated_median"))
        reps[f"@@SGL-SUB-{w}-TE@@"] = fmt(gs.get("te_median"))
        reps[f"@@SGL-SUB-{w}-NONGEN@@"] = fmt(gs.get("nongen_median"), 1)
        reps[f"@@SGL-SUB-{w}-NONGEN-MIN@@"] = fmt(gs.get("nongen_min"), 1)
        reps[f"@@SGL-SUB-{w}-NONGEN-MAX@@"] = fmt(gs.get("nongen_max"), 1)
        reps[f"@@SGL-SUB-{w}-DEN-MIN@@"] = fmt(gs.get("denoise_min"), 2)
        reps[f"@@SGL-SUB-{w}-DEN-MAX@@"] = fmt(gs.get("denoise_max"), 2)
        if hs.get("total_median") and gs.get("generated_median"):
            reps[f"@@SPEEDUP-SUB-{w}-GEN@@"] = fmt(gs["generated_median"] / hs["total_median"], 2)
        else:
            reps[f"@@SPEEDUP-SUB-{w}-GEN@@"] = "--"
        reps[f"@@SGL-SUB-{w}-WALL-MIN@@"] = fmt(gs.get("wall_min"), 1)
        reps[f"@@SGL-SUB-{w}-WALL-MAX@@"] = fmt(gs.get("wall_max"), 1)
        if w == 1024:
            reps["@@SGL-COLD-1024-WALL@@"] = fmt(gs.get("wall_median"))
            reps["@@SGL-COLD-1024-GEN@@"] = fmt(gs.get("generated_median"))
            reps["@@SGL-COLD-1024-DEN@@"] = fmt(gs.get("denoise_median"))
            reps["@@SGL-COLD-1024-VAE@@"] = fmt(gs.get("vae_median"))
            reps["@@SGL-COLD-1024-WALL-MIN@@"] = fmt(gs.get("wall_min"), 1)
            reps["@@SGL-COLD-1024-WALL-MAX@@"] = fmt(gs.get("wall_max"), 1)
            if hs.get("wall_median") and gs.get("wall_median"):
                reps["@@SPEEDUP-COLD-1024@@"] = fmt(gs["wall_median"] / hs["wall_median"], 1)
            else:
                reps["@@SPEEDUP-COLD-1024@@"] = "--"
        if hs.get("wall_median") and gs.get("wall_median"):
            reps[f"@@SPEEDUP-SUB-{w}@@"] = fmt(gs["wall_median"] / hs["wall_median"], 2)
        else:
            reps[f"@@SPEEDUP-SUB-{w}@@"] = "--"
        for key, hk, gk in (("DEN", "denoise_median", "denoise_median"), ("VAE", "vae_median", "vae_median")):
            if hs.get(hk) and gs.get(gk):
                reps[f"@@SPEEDUP-SUB-{w}-{key}@@"] = fmt(gs[gk] / hs[hk], 2)
            else:
                reps[f"@@SPEEDUP-SUB-{w}-{key}@@"] = "--"
    for w in (1024, 2048):
        a = sub.get(str(w), {}).get("h3", {}).get("wall_median")
        b = sub.get(str(w), {}).get("sglang", {}).get("wall_median")
        reps[f"@@SPEEDUP-{w}@@"] = fmt(b / a, 2) if a and b else "--"
    # SGLang 1024^2 pipeline-default (generate at 2048^2 and resize) sensitivity
    sd = summary.get("sglang_default_2k_1024", {}).get("1024", {})
    reps["@@SGL-DEF-1024-WALL@@"] = fmt(sd.get("wall_median"))
    reps["@@SGL-DEF-1024-GEN@@"] = fmt(sd.get("generated_median"))
    reps["@@SGL-DEF-1024-DEN@@"] = fmt(sd.get("denoise_median"))
    reps["@@SGL-DEF-1024-VAE@@"] = fmt(sd.get("vae_median"))
    reps["@@SGL-DEF-1024-N@@"] = str(sd.get("n", "--"))

    lh = quality.get("lighthouse", {})
    reps["@@QUAL-PSNR@@"] = fmt(lh.get("psnr_db"), 2)
    reps["@@QUAL-MSE@@"] = fmt(lh.get("mse"), 2)
    reps["@@QUAL-BLOCK-MEDIAN@@"] = fmt(lh.get("block_psnr_median"), 2)
    reps["@@QUAL-BLOCK-P10@@"] = fmt(lh.get("block_psnr_p10"), 2)
    reps["@@QUAL-BELOW20@@"] = fmt(lh.get("block_frac_below20_pct"), 1)
    reps["@@QUAL-BIAS@@"] = fmt(lh.get("max_abs_channel_bias"), 2)
    reps["@@QUAL-GRAD@@"] = fmt(lh.get("grad_corr_mean"), 2)
    reps["@@QUAL-SSIM@@"] = fmt(lh.get("ssim"), 3)
    reps["@@QUAL-LPIPS@@"] = fmt(lh.get("lpips"), 3)
    mq_path = os.path.join(PD, "matched_quality.json")
    mq = json.load(open(mq_path, encoding="utf-8")) if os.path.exists(mq_path) else {}
    for w in ("1024", "2048"):
        m = mq.get("matched", {}).get(w, {})
        u = mq.get("unmatched", {}).get(w, {})
        reps[f"@@QUAL-MATCH-{w}-PSNR@@"] = fmt(m.get("psnr_mean"))
        reps[f"@@QUAL-MATCH-{w}-MED@@"] = fmt(m.get("psnr_median"))
        reps[f"@@QUAL-MATCH-{w}-MIN@@"] = fmt(m.get("psnr_min"))
        reps[f"@@QUAL-MATCH-{w}-MAX@@"] = fmt(m.get("psnr_max"))
        reps[f"@@QUAL-MATCH-{w}-BLOCK@@"] = fmt(m.get("block_median_mean"), 2)
        reps[f"@@QUAL-MATCH-{w}-GRAD@@"] = fmt(m.get("grad_corr_mean"))
        reps[f"@@QUAL-MATCH-{w}-SSIM@@"] = fmt(m.get("ssim_mean"), 3)
        reps[f"@@QUAL-MATCH-{w}-LPIPS@@"] = fmt(m.get("lpips_mean"), 3)
        reps[f"@@QUAL-UNMATCH-{w}@@"] = fmt(u.get("psnr_mean"))
        reps[f"@@QUAL-UNMATCH-{w}-GRAD@@"] = fmt(u.get("grad_corr_mean"))
        reps[f"@@QUAL-UNMATCH-{w}-SSIM@@"] = fmt(u.get("ssim_mean"), 3)
        reps[f"@@QUAL-UNMATCH-{w}-LPIPS@@"] = fmt(u.get("lpips_mean"), 3)
    d1 = mq.get("dual_vs_igpu_1k", {})
    reps["@@QUAL-1K-DUAL-IGPU-MEAN@@"] = fmt(d1.get("psnr_mean"))
    reps["@@QUAL-1K-DUAL-IGPU-MED@@"] = fmt(d1.get("psnr_median"))
    dp = mq.get("dual_vs_igpu_1k_paired", {})
    reps["@@QUAL-1K-DUAL-IGPU-PAIRED@@"] = fmt(dp.get("psnr_mean"))

    # cross-shape rows
    cross_rows = summary.get("cross", [])
    display_names = {
        "h3_qkv_2k": "H3 qkv (2K)", "h3_fc1_2k": "H3 fc1 (2K)",
        "h3_fc2_2k": "H3 fc2 (2K)", "h3_out_2k": "H3 out (2K)",
        "llm_prefill_qkv": "LLM prefill qkv", "llm_prefill_mlp": "LLM prefill MLP",
        "llm_prefill_down": "LLM prefill down",
        "llm_decode_qkv_m32": "LLM decode qkv (M=32)", "llm_decode_mlp_m32": "LLM decode MLP (M=32)",
        "llm_decode_qkv_m1": "LLM decode qkv (M=1)",
        "bf16_mlp_m512": "MLP (M=512)", "bf16_mlp_m2349": "MLP (M=2349)",
    }
    rows = []
    bf16s = []
    for r in cross_rows:
        res = r.get("result") or {}
        if r["dtype"] == "int8":
            tp = f"{res.get('tops', float('nan')):.1f} TOPS"
        else:
            tp = f"{res.get('tflops', float('nan')):.1f} TF"
            if res.get("tflops"):
                bf16s.append(res["tflops"])
        rows.append((esc(display_names.get(r["name"], r["name"])),
                     "iGPU int8" if r["dtype"] == "int8" else "iGPU bf16",
                     r["M"], r["K"], r["N"], tp, r["dtype"]))
    # NPU slices parsed from logs/npu_slices.log
    npu_rows = []
    npu_log = os.path.join(PD, "logs", "npu_slices.log")
    if os.path.exists(npu_log):
        cur = None
        for line in open(npu_log, encoding="utf-8", errors="ignore"):
            m = re.match(r"=== (\w+) ===", line.strip())
            if m:
                cur = m.group(1)
                continue
            if cur and line.strip().startswith("{"):
                try:
                    j = json.loads(line.strip())
                except Exception:
                    continue
                tp = f"{j.get('tops_wall', 0):.1f} TOPS"
                rows.append((f"NPU {cur} slice", "NPU int8", j.get("m"), j.get("k"), j.get("n"), tp, "npu"))
                npu_rows.append((cur, j.get("tops_wall", 0)))
                cur = None
    # Keep iGPU int8, iGPU bf16, NPU int8 grouped with midrules.
    order = {"int8": 0, "bf16": 1, "npu": 2}
    rows.sort(key=lambda t: order.get(t[6], 9))
    lines, prev = [], None
    for a, b, c, d, e, f, g in rows:
        if prev is not None and g != prev:
            lines.append("\\midrule")
        lines.append(f"{a} & {b} & {c} & {d} & {e} & {f} \\\\")
        prev = g
    reps["@@CROSS-ROWS@@"] = "\n".join(lines)
    reps["@@BF16-TOPS@@"] = fmt(max(bf16s) if bf16s else None, 1)

    tpl = os.path.join(PD, "main_template.tex")
    if not os.path.exists(tpl):
        # first run: current main.tex is the template
        tpl = os.path.join(PD, "main.tex")
    text = open(tpl, encoding="utf-8").read()
    for k, v in reps.items():
        text = text.replace(k, v)
    missing = sorted(set(re.findall(r"@@[A-Z0-9-]+@@", text)))
    open(os.path.join(PD, "main.tex"), "w", encoding="utf-8").write(text)
    print("remaining placeholders:", missing)
    if missing:
        raise SystemExit(f"unresolved placeholders: {missing}")

    # cross figure: two panels so int8 TOPS and bf16 TF are not mixed on one axis
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.9), gridspec_kw={"width_ratios": [2.5, 1]})
    int8_labels, int8_vals, int8_colors, int8_groups = [], [], [], []
    bf16_labels, bf16_vals = [], []
    label_map = {
        "h3_qkv_2k": "H3 qkv", "h3_fc1_2k": "H3 fc1", "h3_fc2_2k": "H3 fc2", "h3_out_2k": "H3 out",
        "llm_prefill_qkv": "prefill qkv", "llm_prefill_mlp": "prefill MLP", "llm_prefill_down": "prefill down",
        "llm_decode_qkv_m32": "decode qkv M32", "llm_decode_mlp_m32": "decode MLP M32",
        "llm_decode_qkv_m1": "decode qkv M1",
    }
    for r in cross_rows:
        res = r.get("result") or {}
        if r["dtype"] == "int8" and res.get("tops") is not None:
            nm = r["name"]
            int8_labels.append(label_map.get(nm, nm.replace("llm_", "").replace("h3_", "")))
            int8_vals.append(res["tops"]); int8_colors.append("#2B6CB0")
            grp = "h3" if nm.startswith("h3_") else ("prefill" if "prefill" in nm else "decode")
            int8_groups.append(grp)
        elif r["dtype"] == "bf16" and res.get("tflops") is not None:
            bf16_labels.append("MLP M=" + r["name"].split("_m")[-1])
            bf16_vals.append(res["tflops"])
    for name, v in npu_rows:
        int8_labels.append(f"NPU {name}")
        int8_vals.append(v); int8_colors.append("#DD6B20"); int8_groups.append("npu")
    if int8_labels:
        ax = axes[0]
        x = list(range(len(int8_labels)))
        ax.bar(x, int8_vals, color=int8_colors, width=0.72)
        for xi, v in zip(x, int8_vals):
            ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1A202C")
        ax.set_xticks(x)
        ax.set_xticklabels(int8_labels, rotation=45, ha="right", fontsize=8.0)
        ax.set_ylabel("int8 throughput (TOPS)", fontsize=9.5)
        ax.set_title("int8 GEMM: iGPU (blue) vs NPU (orange)\ndashed: iGPU peak 40.7 / NPU full-shape 25.8", fontsize=9.8)
        ax.set_ylim(0, 46.5)
        ax.tick_params(axis="y", labelsize=8.0)
        # group separators + labels
        bounds = [i for i in range(1, len(int8_groups)) if int8_groups[i] != int8_groups[i - 1]]
        for b in bounds:
            ax.axvline(b - 0.5, color="#CBD5E0", lw=0.8, ls=":")
        centers = {}
        for i, g in enumerate(int8_groups):
            centers.setdefault(g, []).append(i)
        names = {"h3": "H3 2K", "prefill": "LLM prefill", "decode": "LLM decode", "npu": "NPU N-slices"}
        for g, idx in centers.items():
            ax.text(sum(idx) / len(idx), 42.8, names.get(g, g), ha="center", va="bottom",
                    fontsize=7.5, color="#4A5568")
        ax.axhline(40.7, color="#2B6CB0", lw=0.8, ls="--", alpha=0.7)
        ax.axhline(25.8, color="#DD6B20", lw=0.8, ls="--", alpha=0.7)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if bf16_labels:
        ax = axes[1]
        x = list(range(len(bf16_labels)))
        ax.bar(x, bf16_vals, color="#38A169", width=0.55)
        for xi, v in zip(x, bf16_vals):
            ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color="#1A202C")
        ax.set_xticks(x)
        ax.set_xticklabels(bf16_labels, rotation=20, ha="right", fontsize=8.0)
        ax.set_ylabel("bf16 throughput (TF)", fontsize=9.5)
        ax.set_title("bf16 GEMM (iGPU)", fontsize=9.8)
        ax.set_ylim(0, 17)
        ax.tick_params(axis="y", labelsize=8.0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if int8_labels or bf16_labels:
        fig.tight_layout()
        fig.savefig(os.path.join(PD, "figures", "fig_cross.pdf"))
        fig.savefig(os.path.join(PD, "figures", "fig_cross.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
