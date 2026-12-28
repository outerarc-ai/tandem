# Benchmarks and Evaluation Protocol

See [docs/benchmarks.md](../docs/benchmarks.md) for the full protocol, 1K/2K dual results, SGLang cold-start subset, and matched-latent quality. This file lists the runnable scripts.

## Principles

- **Cold-start only for SGLang comparisons**: fresh process from launch to PNG on disk with warm OS page cache for both engines; Tandem and SGLang use the same prompts, weights, 6 steps, and seed. Warm-server comparisons are not used.
- **Same protocol**: use the same prompts/seeds/resolutions/weights; at least 3 runs, report medians and full ranges; record host load/variance.
- **Verify output**: check file exists, size, sha256/PSNR; do not trust exit code 0 alone.
- **Check profiling**: confirm baseline has no profiler enabled; if enabled, do paired runs and separate trace-export time from compute.
- **Scope**: model/version/config/shape/date must accompany every number; never extrapolate across models/shapes/frameworks.
- **1024²/2048² dual**: Tandem uses the M=1280 / M=4352 NPU buckets; SGLang 1024² uses the per-request `min_generation_area=1024²` override to generate directly at 1024².

## H3 evaluation (20 prompts × 3 seeds × 1024/2048)

```bash
# prompts: benchmarks/prompts_20.json
python3 scripts/eval_h3.py \
  --engine engine/target/release/tandem \
  --model-dir /path/to/config \
  --dit /path/to/dit_aligned.safetensors \
  --te /path/to/te_aligned.safetensors \
  --vae /path/to/vae.safetensors \
  --pdd /path/to/config/pdd_fused_heads.safetensors \
  --prompts benchmarks/prompts_20.json --seeds 42,43,44 --widths 1024,2048 \
  --out-dir runs/h3_dual --env H3_DUAL=1 --env H3_PROFILE=0

# iGPU-only baseline (same prompts/seeds/resolutions)
python3 scripts/eval_h3.py ... --out-dir runs/h3_igpu --env H3_DUAL=0 --env H3_PROFILE=0
```

For SGLang int8 baseline, run the 5-prompt subset (e.g., `p01,p03,p08,p15,p20`) on the same prompts/seeds/resolutions and same protocol; record wall/denoise/VAE/load and full ranges separately. Keep SGLang config fixed and documented.

## Quality metrics

```bash
# Pixel PSNR requires matched initial latents (--latent / shared latent); do not compare unmatched runs.
python3 scripts/quality_metrics.py --ref-dir runs/ref_matched_latent --cand-dir runs/h3_dual --out runs/quality_dual.json
```

- PSNR always; SSIM if `scikit-image` is installed; LPIPS with `--lpips` if `torch` + `lpips` are installed.
- Files are matched by basename; `eval_h3.py` writes `p01_s42_1024x1024.png` — use the same naming for reference/candidate folders.
- **Matched initial latent is required for pixel-wise PSNR.** The engine draws its own initial latent from the seed unless `--latent <f32 bin>` is passed; two engines with different RNGs produce unrelated images (PSNR ~6–12 dB, mean ~9 dB) even for the same prompt and seed. Use a shared latent (as in the matched-latent lighthouse comparison, PSNR 29.42 dB) or compare against a bf16 reference with matched latents.
- A bf16 reference (or SGLang bf16) is optional and was not available for the reported runs; if used, match initial latents and report per-pair mean and block-level outliers with `scripts/compare_images.py` (high-frequency blocks can dominate).
- FID/CLIPScore are optional; if used, document sample size and implementation.
- Full protocol, evaluation matrix, and headline numbers: [docs/benchmarks.md](../docs/benchmarks.md).

## Ablations

| Toggle | How | Expected check |
|---|---|---|
| Zero-copy / aligned pack | run with unaligned source vs aligned pack; compare load time + verify no fallback copy | TE/DiT load, total |
| NPU resident vs fallback | different xclbin configs (kt/n_tile/m_chunk) | NPU TOPS, denoise |
| Dual split | `H3_DUAL=0/1`; bucket table in `tandem-model/src/dual.rs`; diagnostics `H3_QKV_N`/`H3_FC1_G`/`H3_FC1_U`/`H3_FC2_N`/`H3_OUT_N` | linear time, denoise |
| raw-int32 NPU epilogue | compare dual vs iGPU-only MD5/`dual-check`, arbitrary `xs` | bit-exact parity + PSNR |
| Single context vs multi | compare xclbin configs; measure switch cost | per-block time |
| Async pack | enable/disable background pack thread | load/start time |
| Profiling | `H3_PROFILE=0/1` paired | wall vs compute stages |

## Cross-shape GEMM microbenchmarks

```bash
# iGPU / bf16 bench
python3 scripts/cross_shape_bench.py \
  --engine engine/target/release/tandem --config benchmarks/cross_shapes.json --out runs/cross

# NPU bench: build configs first (see npu/README.md), then provide a map:
# {"h3_qkv_2k": {"xclbin": "...", "insts": "...", "k_tile": 768, "ct_k": 128, "n_tile": 64}}
python3 scripts/cross_shape_bench.py ... --npu-map runs/npu_map.json
```

Use `scripts/roofline_395.py` for roofline and dual-split estimates; override default peaks/bandwidth with local measurements.

## Legacy H3 concurrency microbenchmarks

`benchmarks/legacy_h3/` contains the H3-specific iGPU/NPU concurrency and NPU resident-B microbenchmarks used during development (`concurrent_igpu.py`, `concurrent_npu.py`, `npu_int8_gemm_resident.py`). They depend on Triton / IRON and H3 shapes; adapt paths/args before reuse.
