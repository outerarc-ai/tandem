# Paper Artifacts

Analysis scripts, aggregated results, sanitized logs, and quality/output checks for the Tandem paper ([arXiv:2612.46549](https://arxiv.org/abs/2612.46549)). Model weights and the full generated image sets are not committed; the lighthouse PNG pair is included in `quality_pair/` so the headline quality metrics can be recomputed.

## Layout

- `analysis/analyze.py` — aggregates the JSONL results into `analysis/summary.json` and regenerates `figures/fig_e2e.*` (supplementary; not included in the paper). Also summarizes the archived SGLang default 2K+resize 1K runs.
- `analysis/fill_paper.py` — fills the `@@...@@` placeholders in `main_template.tex` (from `analysis/summary.json`, `quality.json`, and `matched_quality.json`), regenerates `figures/fig_cross.*`, and writes `main.tex` (read `main.tex`/`main.pdf`; the template itself is not a standalone document).
- `analysis/make_arch_fig.py` — generates Figure 1 (`figures/fig_arch.*`): system/memory placement and request execution flow.
- `analysis/make_mech_figs.py` — generates Figures 2, 3, 4, and 6 (`fig_npu`, `fig_dual`, `fig_timeline`, `fig_ablation`; timeline parses the archived profile log).
- `analysis/make_qual_fig.py` — generates `figures/fig_qual.*` (lighthouse, p08, p20 matched pairs; needs the PNGs listed in its docstring).
- `analysis/make_quality.py` — assembles `quality.json` from a matched-initial-latent PNG pair by calling `scripts/compare_images.py`; defaults to 8 Tandem raw-int32 runs (3 logged runs + 5 earlier), two SGLang hash clusters (baseline c1-c3 and later validation runs `1bdeb9...`; profiling run and two earlier runs `6902f189...`; inter-cluster PSNR 31.62 dB), and optional SSIM/LPIPS.
- `analysis/make_matched_quality.py` — aggregates the 5-prompt matched-latent subset metrics (matched vs unmatched) into `matched_quality.json`, including block PSNR, gradient correlation, SSIM, and optional LPIPS (`--lpips`).
- `analysis/dual_ab.py` — dual vs iGPU-only paired ablation runner (`--engine`; records prompt/width/height/seed/prompt_tokens; recorded results in `dual_ab/results.jsonl`).
- `h3_runs/results.jsonl` — 120 Tandem runs (20 prompts × 3 seeds × 1024²/2048²); both resolutions use the dual-engine path via the NPU bucket table (1024²: M=1280; 2048²: M=4352; exact padded-M match, calibrated splits, explicit `IgpuOnly` fallback). `h3_runs_igpu_1k/results.jsonl` archives the earlier iGPU-only 1024² runs for reference.
- `sglang_runs/summary.jsonl` + `sglang_runs/*/sglang.log` — 15 fresh-process cold-start SGLang int8 runs at 2048² on the 5-prompt subset. In the published artifact each summary row includes parsed `stages` (`te_encode_s`, `denoise_s`, `vae_decode_s`, `generated_s`) and the PNG `png_sha256`/`png_bytes`/`png_decode_ok` from `outputs_check.json`.
- `sglang_runs_cold_1k/summary.jsonl` + `*/sglang.log` + `*/sglang_cold_cfg.json` — 7 fresh-process cold-start 1024² runs (p01 seeds 42–44; p03, p08, p15, p20 seed 42) with the per-request `min_generation_area=1048576` override; each config is included.
- `sglang_runs_default_2k_1024/` — archived 15 default-behavior SGLang 1024² runs without the override (generated 2048² and resized with LANCZOS), kept as evidence for why the default is not used in the 1024² comparison.
- `sglang_runs_warm_server_1k/` — reused-process steady-state diagnostic (15 requests, not part of the cold-start protocol): `summary.jsonl` (denoise median 8.33 s) and server/request logs; evidence for the 1.22× caveat. Summary PNG paths refer to run outputs not included in the artifact.
- `cross_runs/cross_shapes.jsonl` — 12 iGPU cross-shape GEMM benchmarks; `logs/npu_slices.log` — 4 NPU N-slice benchmarks.
- `dual_ab/results.jsonl` — paired 2048² dual vs iGPU-only ablation (3 alternating runs per arm; all six outputs share the same MD5); `dual_ab_1k/results.jsonl` — paired 1024² ablation (dual 9.13/6.95 s vs iGPU 10.66/8.84 s; all six outputs share the same MD5).
- `quality.json` — matched-latent lighthouse quality (PSNR/MSE/block stats/SSIM/LPIPS/determinism); `matched_quality.json` — 5-prompt matched-latent subset metrics at 1024²/2048² (matched vs unmatched, including SSIM/LPIPS); `sglang_runs/quality_unmatched_latent.json` — the unmatched-latent subset check.
- `quality_pair/tandem_lh_2k.png` and `quality_pair/sglang_lh_2k.png` — the 2048² lighthouse matched-latent PNG pair (Tandem MD5 `326bea...`, SGLang MD5 `1bdeb9...`); committed so `quality.json` can be recomputed.
- `outputs_check.json` — Pillow decode check, size, and SHA-256 for all 142 generated PNGs: 120 Tandem (`h3`) and 22 SGLang (`sglang`: 15 cold-start 2048² + 7 cold-start 1024²).
- `headline_raw/tandem_lh_2k_{1,2,3}.log`, `tandem_lh_2k_wall.txt`, and `md5sums.txt` — 3-run Tandem lighthouse validation (30.42 s wall / 26.98 s denoise / 1.66 s VAE median; all three MD5 `326bea...`). `tandem_lh_2k_profile.log` — single `H3_PROFILE=1` run (30.23 s external wall; log total 29.95 s; 26.58 s denoise; MD5 `326bea...`).
- `sglang_lh_2k_raw_{2,3}/` — additional SGLang lighthouse cold-start logs/summaries/configs (125.95 s wall / 48.17 s denoise and 150.22 s / 46.68 s), retained for provenance; not used as the primary baseline.
- `logs/headline_tandem_{n,p}{1,2,3}.log` and `logs/headline_sglang_c{1,2,3}.log` — sanitized lighthouse run logs for the earlier 6-run Tandem build and the 3-run SGLang baseline; `logs/headline_runs.json` archives their medians.
- `logs/sglang_version.txt` — SGLang/Diffusers version and container digest probe output; `logs/matched_1024_p01_s42.log` — page-cache-cold 1K run (56.29 s total, DiT load 48.21 s).
- `benchmarks/` — prompt list, lighthouse prompt, SGLang subset, cross-shape config.
- `main_template.tex`, `main.tex`, `main.pdf` — paper source and built PDF (24 pages).

## Primary numbers (what the paper reports)

- **2048² primary (5-prompt subset, 15 cold-start runs per engine):** Tandem 30.28 s wall / 29.97 s generated / 26.76 s denoise / 1.60 s VAE; SGLang int8 (15-run cold-start subset) 135.53 s / 41.40 s / 35.83 s / 3.67 s; speedups 4.48× wall, 1.34× denoise, 2.29× VAE. The Tandem subset is from the raw-int32 matrix; the two cold-start campaigns were run separately, and the paper reports medians and full ranges.
- **1024² primary (7 SGLang cold-start runs, direct 1024²):** Tandem 8.94 s wall / 8.63 s generated / 6.81 s denoise / 0.33 s VAE; SGLang 111.31 s / 26.01 s / 24.55 s / 0.75 s. Wall speedup 12.46× is load/startup-dominated (SGLang non-generation 82.0 s median vs 95.0 s at 2048²); denoise speedup 3.60× is a cold-start per-process ratio and includes SGLang's one-time attention import/JIT (~3.1 s). A reused-process diagnostic gives 8.33 s steady-state denoise (Tandem 1.22× faster on compute alone); VAE speedup is 2.26×.
- **2048² single-prompt sensitivity:** Tandem 3-run lighthouse validation 30.42 s wall / 26.98 s denoise / 1.66 s VAE (`headline_raw/`); single profiled run 30.23 s / 26.58 s; SGLang 3-run 125.92 s / 35.02 s / 3.40 s; additional SGLang lighthouse logs retained in `sglang_lh_2k_raw_{2,3}/` for provenance.
- **20-prompt matrix:** 120/120 runs OK; 1024² wall 8.93 s / denoise 6.82 s / VAE 0.33 s; 2048² wall 30.24 s / denoise 26.75 s / VAE 1.60 s.
- **Quality:** lighthouse 29.42 dB PSNR, block median 40.19 dB, SSIM 0.966, LPIPS 0.035; 5-prompt matched subset 20.64 dB mean at 1024² (SSIM 0.769, LPIPS 0.145, gradient correlation 0.66) and 22.10 dB at 2048² (SSIM 0.805, LPIPS 0.171, gradient correlation 0.59); unmatched 10.60/9.19 dB. Quality is against SGLang int8 only; no bf16 reference is available.
- **Determinism/parity:** Tandem raw-int32 lighthouse MD5 `326bea...` across 8 runs (3 logged runs + 5 earlier); an earlier bf16-output build was also bit-identical across 6 runs but MD5 `d2678d...`; SGLang exhibits two hash clusters (`1bdeb9...` baseline c1-c3 + later validation runs; `6902f189...` profiling run + two earlier runs; inter-cluster PSNR 31.62 dB). Dual and iGPU-only outputs are bit-identical (same MD5 at both resolutions; `dual-check` zero mismatches on all four M=512 projection slices).

## Reproduce

```bash
cd paper
python3 analysis/analyze.py          # summary.json + fig_e2e
python3 analysis/make_arch_fig.py    # fig_arch (Figure 1)
python3 analysis/make_mech_figs.py   # fig_npu/fig_dual/fig_timeline/fig_ablation (Figures 2,3,4,6)
python3 analysis/fill_paper.py       # main.tex + fig_cross (requires main_template.tex)
python3 analysis/make_quality.py \
  --sglang-png quality_pair/sglang_lh_2k.png \
  --h3-png quality_pair/tandem_lh_2k.png --out quality.json --lpips
python3 analysis/make_matched_quality.py --root . --lpips  # needs the matched/unmatched PNG pairs
python3 analysis/make_qual_fig.py --root .                  # needs the same PNG pairs
# then compile main.tex with a LaTeX toolchain (e.g. tectonic main.tex)
```

The matched/unmatched 5-prompt PNG pairs are not committed; they can be regenerated from the model pack and the recorded seeds/latents (`analysis/make_latents.py` writes the 512/1k/2k latent files). The lighthouse pair is committed in `quality_pair/`; `make_qual_fig.py` uses it for the lighthouse row and requires the uncommitted p08/p20 PNGs for the other rows.

## Provenance notes

- Measurement dates and host-load conditions are recorded in the per-run logs on one AMD Ryzen AI Max+ 395 machine. To reduce cold-disk-read variance, SGLang cold-start runs used `/dev/shm/dit.safetensors` (tmpfs) and primed the OS page cache for TE/VAE before each run; Tandem reads the aligned pack from the page cache.
- Paths in logs/JSONL are normalized (`paper/...`, `weights/...`, `config`, `engine/target/release/tandem`) and pre-rename engine log prefixes are normalized to `[tandem]`; numeric values are unchanged.
- SGLang's pipeline defaults to `min_generation_area=2048²`, which generates 1024² requests at 2048² and resizes with LANCZOS (`sglang_runs_default_2k_1024/`). For the 1024² comparison we pass a per-request `min_generation_area=1048576` (`1024²`), so SGLang generates directly at 1024² without resize; `sglang_runs_cold_1k/` contains 7 cold-start 1024² runs (median wall 111.31 s). Tandem runs dual-engine at both resolutions via the NPU bucket table (M=1280 for 1024², M=4352 for 2048²). At 1024², Tandem dual reduces denoise from 8.84 s (paired iGPU-only) to 6.95 s and wall from 10.66 s to 9.13 s (1.27×/1.17×); the NPU writes raw int32 accumulators and the iGPU consumer applies `bf16((float)acc * xs * ws)` in fp32, so dual and iGPU-only are bit-identical (same MD5). Matched-latent 1K quality is measured on the 5-prompt subset: 20.64 dB mean PSNR, gradient correlation 0.66 vs 0.02 unmatched (2K: 22.10 dB, 0.59 vs 0.01; p20/p15 hardest at 18.58/18.70 dB in 2K).
- `cross_shapes.json` records the padded `npu_M` (4352) used for the 2K NPU streams; the 1K bucket uses M=1280. NPU throughput rows report padded M/K.
- Recorded metrics from the run logs (reproducible on the same 395 stack): single-prompt sensitivity runs (`headline_raw/`, `sglang_lh_2k_raw_{2,3}/`, `logs/headline_runs.json`), roofline/attention/NPU microbenchmarks (`logs/npu_slices.log` and run logs), `dual-check` zero mismatches, and the raw-int32 single-rounding epilogue analysis. Committed aggregate checks: `matched_quality.json` (20.64/22.10 dB matched subset), `quality.json` (29.42 dB lighthouse), `outputs_check.json` (142/142 decode).
- SGLang non-generation time (~95.0 s median in the 15-run 2048² subset; range 60.4–109.0 s) is log-derived: Python startup/import, pipeline setup/weight loading, per-run setup/save, and shutdown; see `sglang_runs/*/sglang.log`.
