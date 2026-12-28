#!/usr/bin/env python3
"""Aggregate H3 / SGLang / cross-shape results, generate figures and stats."""
import argparse
import csv
import json
import os
import re
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 3) if xs else None


def parse_sglang_log(path):
    out = {}
    if not os.path.exists(path):
        return out
    text = open(path, encoding="utf-8", errors="ignore").read()
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    for key, pat in {
        "te_encode_s": r"MiniMaxH3TextEncodingStage\] finished in ([0-9.]+) seconds",
        "denoise_s": r"MiniMaxH3DenoisingStage\] finished in ([0-9.]+) seconds",
        "vae_decode_s": r"MiniMaxH3DecodingStage\] finished in ([0-9.]+) seconds",
        "generated_s": r"Pixel data generated successfully in ([0-9.]+) seconds",
    }.items():
        vals = re.findall(pat, text)
        if vals:
            out[key] = float(vals[-1])
    return out


def summarize_h3(rows):
    ok = [r for r in rows if r.get("ok")]
    res = {"n_total": len(rows), "n_ok": len(ok)}
    for w in (1024, 2048):
        g = [r for r in ok if int(r["width"]) == w]
        if not g:
            continue
        stg = lambda k: [r.get("stages", {}).get(k) for r in g]
        res[str(w)] = {
            "n": len(g),
            "dual_status": sorted(set(r.get("stages", {}).get("dual_status") for r in g)),
            "wall_median": med([r["wall_s"] for r in g]),
            "wall_mean": mean([r["wall_s"] for r in g]),
            "wall_min": round(min(r["wall_s"] for r in g), 3),
            "wall_max": round(max(r["wall_s"] for r in g), 3),
            "wall_std": round(st.pstdev([r["wall_s"] for r in g]), 3),
            "denoise_median": med(stg("denoise_s")),
            "denoise_mean": mean(stg("denoise_s")),
            "vae_median": med(stg("vae_decode_s")),
            "vae_mean": mean(stg("vae_decode_s")),
            "te_median": med(stg("te_encode_s")),
            "te_mean": mean(stg("te_encode_s")),
            "dit_load_median": med(stg("dit_load_s")),
            "dit_load_mean": mean(stg("dit_load_s")),
            "total_median": med(stg("total_s")),
            "per_prompt_wall_median": {
                p: med([r["wall_s"] for r in g if r["prompt_id"] == p])
                for p in sorted(set(r["prompt_id"] for r in g))
            },
            "per_prompt_denoise_median": {
                p: med([r["stages"].get("denoise_s") for r in g if r["prompt_id"] == p])
                for p in sorted(set(r["prompt_id"] for r in g))
            },
        }
    return res


def sglang_stages(r, pd=None, sub=None):
    if r.get("stages"):
        return r["stages"]
    lp = r.get("log", "")
    if not os.path.exists(lp) and pd:
        stem = os.path.basename(r["out_dir"].rstrip("/"))
        subs = (sub,) if sub else ("sglang_runs", "sglang_runs_cold_1k", "sglang_runs_default_2k_1024")
        for s in subs:
            cand = os.path.join(pd, s, stem, "sglang.log")
            if os.path.exists(cand):
                lp = cand
                break
    return parse_sglang_log(lp)


def sglang_nongen(rows, logs):
    """Per-run non-generation time: wall minus the logged generation segment."""
    out = []
    for r, x in zip(rows, logs):
        g = x.get("generated_s")
        if g is not None:
            out.append(r["wall_s"] - g)
    return out


def summarize_sglang(rows, pd=None, sub=None):
    ok = [r for r in rows if r.get("returncode") == 0]
    res = {"n_total": len(rows), "n_ok": len(ok)}
    for w in (1024, 2048):
        g = [r for r in ok if int(r["width"]) == w]
        if not g:
            continue
        logs = [sglang_stages(r, pd, sub) for r in g]
        ng = sglang_nongen(g, logs)
        res[str(w)] = {
            "n": len(g),
            "wall_median": med([r["wall_s"] for r in g]),
            "wall_mean": mean([r["wall_s"] for r in g]),
            "wall_min": round(min(r["wall_s"] for r in g), 3),
            "wall_max": round(max(r["wall_s"] for r in g), 3),
            "denoise_median": med([x.get("denoise_s") for x in logs]),
            "denoise_mean": mean([x.get("denoise_s") for x in logs]),
            "denoise_min": round(min(x["denoise_s"] for x in logs if x.get("denoise_s") is not None), 3),
            "denoise_max": round(max(x["denoise_s"] for x in logs if x.get("denoise_s") is not None), 3),
            "vae_median": med([x.get("vae_decode_s") for x in logs]),
            "vae_mean": mean([x.get("vae_decode_s") for x in logs]),
            "te_median": med([x.get("te_encode_s") for x in logs]),
            "generated_median": med([x.get("generated_s") for x in logs]),
            "nongen_median": med(ng),
            "nongen_min": round(min(ng), 3) if ng else None,
            "nongen_max": round(max(ng), 3) if ng else None,
        }
    return res


def subset_stats(rows, prompt_ids, w, sglang=False, pd=None, sub=None):
    def ok(r):
        return r.get("ok", r.get("returncode") == 0)
    g = [r for r in rows if ok(r) and r["prompt_id"] in prompt_ids and int(r["width"]) == w]
    if sglang:
        logs = [sglang_stages(r, pd, sub) for r in g]
        ng = sglang_nongen(g, logs)
        return {
            "n": len(g),
            "wall_median": med([r["wall_s"] for r in g]),
            "denoise_median": med([x.get("denoise_s") for x in logs]),
            "vae_median": med([x.get("vae_decode_s") for x in logs]),
            "te_median": med([x.get("te_encode_s") for x in logs]),
            "generated_median": med([x.get("generated_s") for x in logs]),
            "wall_min": round(min(r["wall_s"] for r in g), 3),
            "wall_max": round(max(r["wall_s"] for r in g), 3),
            "denoise_min": round(min(x["denoise_s"] for x in logs if x.get("denoise_s") is not None), 3),
            "denoise_max": round(max(x["denoise_s"] for x in logs if x.get("denoise_s") is not None), 3),
            "nongen_median": med(ng),
            "nongen_min": round(min(ng), 3) if ng else None,
            "nongen_max": round(max(ng), 3) if ng else None,
        }
    return {
        "n": len(g),
        "wall_median": med([r["wall_s"] for r in g]),
        "denoise_median": med([r.get("stages", {}).get("denoise_s") for r in g]),
        "vae_median": med([r.get("stages", {}).get("vae_decode_s") for r in g]),
        "te_median": med([r.get("stages", {}).get("te_encode_s") for r in g]),
        "total_median": med([r.get("stages", {}).get("total_s") for r in g]),
    }


def plot_e2e(h3_rows, sgl_rows, out_dir, sgl_cold_rows=None):
    ok = [r for r in h3_rows if r.get("ok")]
    prompts = sorted(set(r["prompt_id"] for r in ok))
    sgl_ok = [r for r in sgl_rows if r.get("returncode") == 0]
    sgl_cold_1k = [r for r in (sgl_cold_rows or []) if r.get("returncode") == 0 and int(r["width"]) == 1024]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.8), sharey=False)
    handles, labels = [], []
    for ax, w in zip(axes, (1024, 2048)):
        g = [r for r in ok if int(r["width"]) == w]
        per = [st.median([r["wall_s"] for r in g if r["prompt_id"] == p]) for p in prompts]
        per_den = [st.median([r["stages"]["denoise_s"] for r in g if r["prompt_id"] == p]) for p in prompts]
        x = np.arange(len(prompts))
        ax.plot(x, per, "o-", ms=4, lw=1.4, color="#2B6CB0", label="Tandem wall (median of 3 seeds)")
        ax.plot(x, per_den, "s--", ms=3.6, lw=1.2, color="#DD6B20", label="Tandem denoise")
        sy = []
        if w == 1024:
            if sgl_cold_1k:
                cold_prompts = sorted(set(r["prompt_id"] for r in sgl_cold_1k))
                h3_sub = [st.median([r["wall_s"] for r in g if r["prompt_id"] == p]) for p in cold_prompts]
                sgl_med = st.median([r["wall_s"] for r in sgl_cold_1k])
                h3_med = st.median(h3_sub)
                txt = (f"subset median wall: {h3_med:.1f} s vs {sgl_med:.1f} s\n"
                       f"({sgl_med / h3_med:.2f}$\\times$; SGLang 1K cold-start)")
                ax.text(0.02, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.4,
                        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#C53030", lw=0.6, alpha=0.9))
        else:
            sg = [r for r in sgl_ok if int(r["width"]) == w]
            if sg:
                sx, sy = [], []
                for p in sorted(set(r["prompt_id"] for r in sg)):
                    if p in prompts:
                        sx.append(prompts.index(p))
                        sy.append(st.median([r["wall_s"] for r in sg if r["prompt_id"] == p]))
                ax.plot(sx, sy, "^", ms=8, color="#C53030", mec="white", mew=0.6,
                        label="SGLang wall (5-prompt subset)")
                h3_sub = [st.median([r["wall_s"] for r in g if r["prompt_id"] == p])
                          for p in sorted(set(r["prompt_id"] for r in sg))]
                sgl_med = st.median(sy)
                h3_med = st.median(h3_sub)
                txt = f"subset median wall: {h3_med:.1f} s vs {sgl_med:.1f} s ({sgl_med / h3_med:.2f}$\\times$)"
                ax.text(0.02, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.4,
                        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F5", ec="#C53030", lw=0.6, alpha=0.9))
        ax.set_title(f"${w}^2$ (dual)", fontsize=10.5)
        ax.set_xlabel("prompt", fontsize=9)
        ax.set_ylabel("seconds", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(prompts, fontsize=7.8, rotation=45, ha="right")
        ax.tick_params(axis="y", labelsize=8.0)
        ax.set_ylim(0, max(max(per), max(per_den), *(sy if sy else [0])) * (1.45 if w == 1024 else 1.18))
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.0,
               frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out_dir, "figures", "fig_e2e.pdf"))
    fig.savefig(os.path.join(out_dir, "figures", "fig_e2e.png"), dpi=200)
    plt.close(fig)


def summarize_cross(rows, npu_log):
    out = []
    for r in rows:
        out.append({"name": r["name"], "M": r["M"], "M_run": r.get("M_run", r["M"]), "K": r["K"], "N": r["N"],
                    "dtype": r["dtype"], "engine": r["engine"], "result": r.get("result")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default=os.path.join(os.path.dirname(__file__), ".."))
    args = ap.parse_args()
    pd = os.path.abspath(args.paper_dir)
    h3 = read_jsonl(os.path.join(pd, "h3_runs", "results.jsonl"))
    sgl = read_jsonl(os.path.join(pd, "sglang_runs", "summary.jsonl"))
    sgl_cold_1k = read_jsonl(os.path.join(pd, "sglang_runs_cold_1k", "summary.jsonl"))
    sgl_default = read_jsonl(os.path.join(pd, "sglang_runs_default_2k_1024", "summary.jsonl"))
    cross = read_jsonl(os.path.join(pd, "cross_runs", "cross_shapes.jsonl"))
    subset = json.load(open(os.path.join(pd, "benchmarks", "sglang_subset.json")))["prompt_ids"]
    h3s = summarize_h3(h3)
    sgls = summarize_sglang(sgl, pd, "sglang_runs")
    summary = {
        "h3": h3s,
        "sglang": sgls,
        "sglang_cold_1k": summarize_sglang(sgl_cold_1k, pd, "sglang_runs_cold_1k"),
        "sglang_default_2k_1024": summarize_sglang(sgl_default, pd, "sglang_runs_default_2k_1024"),
        "subset": {
            str(w): {
                "h3": subset_stats(h3, subset, w),
                "sglang": subset_stats(
                    sgl_cold_1k if w == 1024 else sgl, subset, w, sglang=True, pd=pd,
                    sub="sglang_runs_cold_1k" if w == 1024 else "sglang_runs",
                ),
            } for w in (1024, 2048)
        },
        "cross": summarize_cross(cross, None),
    }
    with open(os.path.join(pd, "analysis", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    if h3:
        plot_e2e(h3, sgl, pd, sgl_cold_1k)
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
