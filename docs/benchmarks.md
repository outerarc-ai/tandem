# Benchmarks and Evaluation Protocol

## Principles

- **Cold vs warm**: cold-start = fresh process from launch to PNG on disk; warm = reused process. State the OS page-cache condition explicitly: in this repo "cold-start" means warm OS page cache (after a previous run) for both engines; SGLang still reads and copies weights into HIP allocations on every run. Page-cache-cold Tandem runs (earlier build): 57.17 s at 2048² (mmap registration 16.2 + 12.7 s) and 56.29 s total / 56.9 s wall at 1024² (log: `paper/logs/matched_1024_p01_s42.log`, DiT load 48.2 s) vs 28.6 s / 8.9 s warm; SGLang first cold-cache 2048² run: 311.66 s including 47.3 s of JIT. All SGLang comparisons in this repository are cold-start; a reused-process warm-server diagnostic is mentioned only as a steady-state caveat and is not used as the primary baseline.
- **Measurement campaigns**: compare engines under the same protocol and report medians and full ranges. SGLang and Tandem cold-start campaigns may be run on different days, so we report full ranges and avoid over-interpreting sub-second differences. To reduce cold-disk-read variance, SGLang cold-start runs used `/dev/shm/dit.safetensors` (tmpfs) and primed the OS page cache for TE/VAE before each run.
- **Verify output**: check file exists, size, sha256/PSNR; do not trust exit code 0 alone.
- **Check profiling**: baseline must have no profiler enabled; if enabled, do paired runs and separate trace-export time from compute. In this engine, `H3_PROFILE` is value-based: unset or `0` disables, `1` enables.
- **Scope**: model/version/config/shape/date must accompany every number; never extrapolate across models/shapes/frameworks.

## Primary 2K comparison (5-prompt subset, 6 steps)

The primary 2048² comparison uses the 15-run SGLang cold-start subset and the 15-run Tandem raw-int32 subset on the same prompts (`p01,p03,p08,p15,p20` × seeds 42,43,44), 6 steps, seed 42 for the lighthouse quality check. Both columns are medians of 15 fresh-process cold starts; the separate measurement campaigns and full ranges are described below.

| Metric | Tandem (dual) | SGLang int8 convrot |
|---|---:|---:|
| Cold-start wall | **30.28 s** | 135.53 s |
| Generation segment† | 29.97 s | 41.40 s |
| Denoise | **26.76 s** | 35.83 s |
| VAE decode | **1.60 s** | 3.67 s |
| TE encode | 1.09 s | 0.91 s |
| Non-generation / load+startup‡ | 1.97 s (load timers; 2.03 s 15-run median) | 95.0 s (non-generation) |
| Cold-start wall speedup | **4.48×** | — |
| Denoise speedup | **1.34×** | — |

† "Generation segment" is not a pure compute comparison: Tandem's `total_s` includes tokenization, TE encode/pinning, DiT load, and PNG encode, while SGLang's `Pixel generated successfully` excludes model load; use wall time for end-to-end and denoise/VAE rows for compute.
‡ Definitions differ: Tandem is the sum of overlapping TE encode (incl. pinning) and DiT load timers (1.08 + 0.89 s = 1.97 s in the 3-run lighthouse validation; 1.09 + 0.94 s = 2.03 s median over the 15-run subset; wall minus `total_s` is ~0.3 s); SGLang is per-run wall minus generation (median 95.0 s, range 60.4–109.0 s), covering Python startup/import, pipeline setup, weight loading, save/shutdown, and per-run setup.

- **Single-prompt lighthouse sensitivity (2048², 6 steps, seed 42, same prompt/latent).** Tandem raw-int32 3-run lighthouse validation (`paper/headline_raw/`): wall 30.42 s, denoise 26.98 s, VAE 1.66 s, TE 1.08 s, DiT load 0.89 s (load timers 1.97 s; all three MD5 `326bea...`). SGLang same-prompt 3-run set: wall 125.92 s, denoise 35.02 s, VAE 3.40 s (`paper/logs/headline_runs.json`).
- **Measurement variance.** SGLang cold-start wall varies widely across runs (103–152 s at 2048²); we report medians and full ranges. A separate 3-run lighthouse check (Tandem 30.42/26.98/1.66 s vs SGLang 125.92/35.02/3.40 s) is consistent with the subset medians.
- SGLang baseline: `0.5.22.dev542+g9f5d87125`, Diffusers 0.37.0, image `rocm/sgl-dev:v0.5.21-rocm724-gfx1151-20261008` (digest `sha256:784279c91ac7294d7b467f4b1c7ffafd2a3c405799fc05f23173137905bf2f1b`), comfy-kitchen int8 backend, `component_residency=all=resident`, `minimax_h3_adaln_online=false`, `warmup_mode=off`, profiling disabled. Version probe output: `paper/logs/sglang_version.txt`.
- Rust runs: the raw-int32 build is bit-identical across eight runs (three logged runs plus five earlier; MD5 `326bea...`); an earlier bf16-output build was also bit-identical across six runs but produced MD5 `d2678d467ce6bbb411ffa10dbcff7d3e`. SGLang exhibits two hash clusters: baseline c1–c3 and the later validation runs share MD5 `1bdeb9dd1346d0d8d72855f37602d906` (SHA-256 `70077c...`), while the profiling run and two earlier runs fall in `6902f189...`; inter-cluster PSNR is 31.62 dB (MSE 44.82). The 29.42 dB cross-implementation PSNR (MSE 74.3882, block median 40.19 dB, 2.73% blocks <20 dB, SSIM 0.966, LPIPS 0.035) is therefore comparable to SGLang's own run-to-run cluster difference. Dual and iGPU-only outputs are bit-identical (same md5 at 1024²/2048²; `dual-check` zero mismatches on all four M=512 projection slices).
- Profiling check: SGLang baseline had no profiler enabled; enabling it only added ~14.1 s trace export, compute stages unchanged. Engine `H3_PROFILE=1` 2K lighthouse run: 30.23 s wall / 26.58 s denoise vs the 3-run lighthouse median 30.42 s / 26.98 s (single profiled run, noise-level; `paper/headline_raw/tandem_lh_2k_profile.log`).
- Raw per-run logs for the SGLang subset and the sanitized baseline logs are committed under `paper/logs/` and `paper/sglang_runs*/`; aggregated results, analysis scripts, and quality/output checks are in `paper/`.

## 20-prompt matrix (raw-int32 engine)

120 runs: 20 prompts (`benchmarks/prompts_20.json`) × 3 seeds (42, 43, 44) × 2 resolutions (1024², 2048²), 6 steps, `H3_PROFILE=0`, `H3_LOAD_THREADS=24`, `H3_VAE_BATCH=9`, release engine binary, aligned packs. Both resolutions use the dual-engine path (1024²: M=1280 NPU slices, seq_len=1088 padded to 1280; 2048²: M=4352).

| Metric | 1024² (dual) | 2048² (dual) |
|---|---:|---:|
| Runs OK | 60/60 | 60/60 |
| Wall median (mean) | 8.93 s (8.95 s) | 30.24 s (30.32 s) |
| Wall min–max | 8.79–9.31 s | 29.87–31.10 s |
| Denoise median | 6.82 s | 26.75 s |
| VAE decode median | 0.33 s | 1.60 s |
| TE encode median (includes pin) | 1.08 s | 1.08 s |
| DiT load median | 0.89 s | 0.95 s |

- Both resolutions use the dual-engine path through an explicit bucket table: 1024² selects M=1280 (seq_len=1088 padded to 1280, 17.6% padding) and 2048² selects M=4352; both buckets use qkv 7168, fc1 9472, fc2 1536, out 1408 NPU columns. Selection requires an exact padded-M bucket match and rows ≥ `H3_DUAL_MIN_ROWS` (1024); unsupported shapes run iGPU-only with a logged reason. Splits are table-driven per bucket (currently identical for both buckets, independently overridable for calibration), not auto-tuned at runtime.
- Paired ablation on the 2048² lighthouse prompt (3 alternating runs per arm; `paper/dual_ab/`): dual wall 30.84 s / denoise 27.10 s vs iGPU-only wall 37.23 s / denoise 34.08 s (1.21× wall / 1.26× denoise; median DiT load 0.90 vs 0.51 s). Each arm is bit-identical across its runs, and dual vs iGPU-only outputs are bit-identical (same MD5): the NPU writes raw int32 accumulators and the iGPU consumer applies `bf16((float)acc * xs * ws)` in fp32 (single rounding, arbitrary non-power-of-two `xs`). The ablation used the engine's own seeded latent while the lighthouse quality pair used the extracted SGLang latent, which is why their MD5s differ.
- Paired 1024² ablation (p01, seed 42, 3 alternating runs per arm; `paper/dual_ab_1k/`): dual wall 9.13 s / denoise 6.95 s vs iGPU-only 10.66 s / 8.84 s (1.17× wall, 1.27× denoise; median DiT load 0.84 vs 0.47 s), each arm and both arms bit-identical (same MD5).
- Stage timers can overlap (TE encode includes TE weight loading/pinning and runs concurrently with DiT loading); wall time is authoritative.
- **1K split sensitivity** (p01, seed 42, paired runs): changing one bucket split at a time around the default gave qkv 6656 6.84–6.90 s, qkv 7680 7.04–7.10 s, fc1 8448 6.84–6.98 s, fc2 1664 7.12–7.20 s, out 1536 6.97–7.10 s vs base 6.92–6.96 s denoise. The default splits sit near a flat optimum; runtime auto-tuning was rejected because the gain is within noise and would add jitter and break bit-reproducibility.

## SGLang 5-prompt subset

22 cold-start runs: prompts p01, p03, p08, p15, p20 × seeds 42, 43, 44 × resolution 2048² (15 runs), plus 1024² cold-start runs (p01 seeds 42–44; p03, p08, p15, p20 seed 42; 7 runs), 6 steps, SGLang int8 ConvRot with `component_residency=all=resident`, no warmup, profiling disabled. For 1024² we pass the per-request `min_generation_area=1048576` (`1024²`) override so SGLang generates directly at 1024²; the pipeline default `2048²` would generate at 2048² and resize with LANCZOS.

| Metric (medians) | 1024² Tandem (dual) | 1024² SGLang cold‡ | 2048² Tandem (dual) | 2048² SGLang cold |
|---|---:|---:|---:|---:|
| Internal generation | 1024² | 1024² | 2048² | 2048² |
| Wall (s) | 8.94 | 111.31‡ | 30.28 | 135.53 |
| Generated stage (s) | 8.63 | 26.01‡ | 29.97 | 41.40 |
| Denoise (s) | 6.81 | 24.55‡ | 26.76 | 35.83 |
| VAE decode (s) | 0.33 | 0.75‡ | 1.60 | 3.67 |
| Cold-start wall speedup | 12.46× | — | 4.48× | — |
| Denoise speedup | 3.60× (cold-start) | — | 1.34× | — |

- Tandem cells are medians of 15 fresh-process cold-start runs (dual-engine at both resolutions: M=1280 slices for 1024², M=4352 for 2048²). SGLang 2048² is 15 cold-start runs; SGLang 1024² cold‡ is 7 fresh-process cold-start runs (p01 seeds 42–44; p03, p08, p15, p20 seed 42; each reloads 46 GB; wall 80.4–166.2 s). The first request in a fresh process pays a one-time ~3.1 s AITer attention import/JIT (server logs: first request 11.47 s vs subsequent 8.13–8.46 s), which shifts the median but does not explain the spread (16.90–29.47 s); the residual spread reflects host load.
- **1K steady-state caveat**: SGLang's fresh-process 1K denoise includes the one-time attention import/JIT; a reused-process diagnostic (15 requests, not part of the cold-start protocol) measured 8.33 s steady-state denoise, i.e., Tandem's 6.81 s is 1.22× faster on compute alone. The 3.60× figure therefore characterizes the cold-start protocol, not steady-state compute; the 12.46× wall ratio is load/startup-dominated.
- All 22 SGLang outputs (15 at 2048² + 7 at 1024²) and all 120 Tandem outputs decode as valid RGB PNGs (see `paper/outputs_check.json`).
- "Generated stage" is not a pure compute comparison: Tandem's `total_s` (8.63 s at 1K, 29.97 s at 2K) includes tokenization, TE encode/pinning, DiT load, and PNG encode, while SGLang's `Pixel data generated successfully` (26.01 s / 41.40 s) excludes model load; use wall time for end-to-end and denoise/VAE rows for compute.
- **1024² is resolution-matched and dual-engine**: all 7 SGLang 1024² runs generated at 1024² (no resize). SGLang's cold-start wall (111.31 s, range 80.4–166.2 s) is load/startup-dominated (non-generation 82.0 s median vs 95.0 s at 2048²; the 1K runs used the tmpfs/primed-cache protocol described in Experimental setup), so the 12.46× wall ratio reflects SGLang's fixed ~82–95 s load/startup time rather than resolution scaling. At 2048², Tandem dual is 1.34× faster in denoise (26.76 vs 35.83 s) and 4.48× faster in cold-start wall.
- With the pipeline default `min_generation_area=2048²` (no override; archived in `paper/sglang_runs_default_2k_1024/`), all 15 SGLang 1024² runs generated at 2048² and resized with LANCZOS; medians were 140.19 s wall, 40.96 s generated, 35.81 s denoise, and 3.55 s VAE. That default is 2K-scale work and is not used for the 1024² comparison.
- SGLang cold-start wall ranges 103.1–152.1 s at 2048² and 80.4–166.2 s at 1024², dominated by weight loading and host state; stage medians isolate the compute comparison.
- **Quality**: the engines' default seeded latents differ, so the unmatched subset PSNR (~9–11 dB) is not a quality measure. We additionally inject SGLang's initial latent into Tandem for the 5 subset prompts (seed 42) at both resolutions: matched-latent PSNR is 20.64 dB mean at 1024² (median 20.12, range 17.55–24.26) and 22.10 dB mean at 2048² (median 21.08, range 18.58–29.75), with gradient correlation 0.66/0.59 vs 0.02/0.01 unmatched, mean per-prompt block medians 24.85/28.95 dB, SSIM 0.769/0.805, and LPIPS 0.145/0.171. For most prompts visual inspection shows the same scene/composition; hardest are p20 at 2048² (18.58 dB, block median 21.32 dB, gradient correlation 0.37, SSIM 0.644, LPIPS 0.307, 40.3% blocks <20 dB, with larger structural deviations) and p15 at 2048² (18.70 dB, block median 23.38 dB, gradient correlation 0.34, SSIM 0.700, LPIPS 0.240, 33.8% blocks <20 dB); at 1024² p01 is lowest (17.55 dB). Lighthouse and p08 differ mainly in fine detail and color amplified by the sampler; p20 shows larger structural deviations. The lighthouse prompt gives 29.42 dB (block median 40.19 dB, SSIM 0.966, LPIPS 0.035), comparable to SGLang's own 31.62 dB inter-cluster PSNR; matched-latent pixel PSNR is prompt-sensitive. A bf16 reference is not available; quality is measured against SGLang int8 only. Dual and iGPU-only outputs are bit-identical: the NPU writes raw int32 accumulators and the iGPU consumer applies `bf16((float)acc * xs * ws)` in fp32 (single rounding, arbitrary non-power-of-two `xs`); `dual-check` reports zero mismatches on all four M=512 projection slices and end-to-end 1024²/2048² MD5s are identical. See `paper/matched_quality.json` and `paper/quality.json`.

## Cross-shape microbenchmarks

- iGPU int8: H3 2K shapes 34.9–36.0 TOPS; LLM prefill (M=512) 22.9–31.0 TOPS; decode M=32 3.8–6.6 TOPS; M=1 0.2 TOPS.
- iGPU bf16: 13.1–14.3 TF on M=512/2349 MLP shapes.
- NPU int8 slices (isolated, M padded 4352): qkv N=7168 23.0 TOPS wall (25.7 kernel-only), fc1 N=9472 22.6 (25.1), fc2 K=15360 N=1536 17.1 (18.7), out K=7680 N=1408 16.2 (18.0); the full-qkv single-engine benchmark (N=21504, M padded to 4352) reaches 25.8 TOPS in 38.98 ms (24.7 TOPS on the unpadded M=4160 basis; practical ceiling, 33.3 TOPS inner loop not reached by single-depth L1). These NPU numbers are NPU-slice only (raw-int32 drain); the per-channel scale application runs on the iGPU consumer and is not included in isolated NPU throughput.

## H3 evaluation matrix (paper)

- 20 prompts (`benchmarks/prompts_20.json`) × 3 seeds × 1024²/2048².
- Engines: Tandem dual at both 1024² and 2048² (M=1280 / M=4352 NPU buckets), and SGLang int8 on a 5-prompt subset (`benchmarks/sglang_subset.json`: p01, p03, p08, p15, p20). A bf16 reference model is not available; quality is measured against matched-latent SGLang (lighthouse + 5-prompt subset) and determinism checks.
- Record per run: prompt id, seed, resolution, wall, TE load/encode, DiT load, denoise, VAE decode, dual status, output sha256/size.

```bash
python3 scripts/eval_h3.py \
  --engine engine/target/release/tandem \
  --model-dir /path/to/config \
  --dit /path/to/dit_aligned.safetensors \
  --te /path/to/te_aligned.safetensors \
  --vae /path/to/vae.safetensors \
  --pdd /path/to/config/pdd_fused_heads.safetensors \
  --prompts benchmarks/prompts_20.json --seeds 42,43,44 --widths 1024,2048 \
  --out-dir runs/h3_dual --env H3_DUAL=1 --env H3_PROFILE=0

# 5-prompt subset
python3 scripts/eval_h3.py ... --prompt-ids p01,p03,p08,p15,p20 --out-dir runs/h3_subset
```

SGLang baseline: see `benchmarks/sglang/README.md` (script + 5-prompt subset; the script generates the temporary config JSON); use the same prompts/seeds/resolutions and same host conditions.

## Quality metrics

```bash
# Pixel PSNR requires matched initial latents (--latent / shared latent); do not compare unmatched runs.
python3 scripts/quality_metrics.py --ref-dir runs/ref_matched_latent --cand-dir runs/h3_dual --out runs/quality_dual.json
```

- PSNR always; SSIM if `scikit-image` is installed; LPIPS with `--lpips` if `torch` + `lpips` are installed.
- Naming convention: files are matched by basename; `eval_h3.py` writes `p01_s42_1024x1024.png`, so use the same naming for reference/candidate folders.
- For block-level PSNR / gradient metrics use `scripts/compare_images.py a.png b.png 64 --json quality_blocks.json`.
- FID/CLIPScore are optional; if used, document sample size and implementation.

## Ablations

| Toggle | How | Expected check |
|---|---|---|
| Zero-copy / aligned pack | run with unaligned source vs aligned pack; compare load time + verify no fallback copy | TE/DiT load, total |
| NPU resident vs fallback | different xclbin configs (kt/n_tile/m_chunk) | NPU TOPS, denoise |
| Dual split | `H3_DUAL=0/1`; adjust split constants in `tandem-model/src/dual.rs` | linear time, denoise |
| raw-int32 NPU epilogue | compare dual vs iGPU-only MD5/`dual-check`, arbitrary `xs` | bit-exact parity + PSNR |
| Single context vs multi | compare xclbin configs; measure switch cost | per-block time |
| Async pack | enable/disable background pack thread | load/start time |
| Profiling | `H3_PROFILE=0/1` paired | wall vs compute stages |

Measured ablations (2048² unless noted): dual vs iGPU-only 30.84/27.10 s vs 37.23/34.08 s (2K paired), 9.13/6.95 s vs 10.66/8.84 s (1K paired); raw-int32 epilogue is associated with +1.07 s at 2K (bf16-output 25.68 s → raw-int32 26.75 s denoise) and −0.11 s at 1K (6.93 → 6.82 s, within noise) in unpaired comparisons (the 1K bf16-output raw log was not retained) while giving bit-exact dual/iGPU parity and arbitrary `xs`; `silu_mul_rotq` 4-column 866.7→565.4 ms; `modulate_rotq` fusion 727→433 ms; VAE big-tile + batch 9 decode 1.60 s in the 2K matrix (1.66 s in the 3-run lighthouse validation).

## Cross-shape GEMM microbenchmarks

`benchmarks/cross_shapes.json` covers H3 DiT projections plus LLM-like prefill/decode shapes; add bf16 shapes as needed.

```bash
python3 scripts/cross_shape_bench.py \
  --engine engine/target/release/tandem --config benchmarks/cross_shapes.json --out runs/cross

# NPU: build configs first (see npu/README.md), then pass a map:
# {"h3_qkv_2k": {"xclbin": "...", "insts": "...", "k_tile": 768, "ct_k": 128, "n_tile": 64}}
python3 scripts/cross_shape_bench.py ... --npu-map runs/npu_map.json
```

- For NPU insts built for padded M (e.g., H3 M=4160 → 4352), set `"npu_M": 4352` in the shape entry or map accordingly.
- Use `scripts/roofline_395.py --dual` for roofline and split estimates; override default peaks/bandwidth with local measurements.

## Legacy H3 concurrency microbenchmarks

`benchmarks/legacy_h3/` contains the H3-specific iGPU/NPU concurrency and NPU resident-B microbenchmarks used during development (`concurrent_igpu.py`, `concurrent_npu.py`, `npu_int8_gemm_resident.py`). They depend on Triton / IRON and H3 shapes; adapt paths/args before reuse.
