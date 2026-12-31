# Tandem — MiniMax-H3-Image inference on AMD Ryzen AI MAX 395

A native **Rust + HIP/C++ + XDNA2 NPU** inference engine for the **Comfy-Org W8A8 ConvRot quantized** MiniMax-H3-Image on AMD Ryzen AI MAX+ 395 (Strix Halo, `gfx1151` iGPU + XDNA2 NPU, 128GB unified LPDDR5X). The DiT's four linear projections and the TE use int8 weights/activations with 256-way Hadamard rotation and per-channel scales; attention/elementwise remain bf16 and the VAE uses fp16 weights. We do not evaluate the bf16 checkpoint, and no bf16 reference is available.

This repository contains the engine, iGPU/NPU kernels, aligned-pack tooling, benchmark/evaluation scripts, and documentation. Original Tandem code is licensed under **MITNC-1.1** (MIT + No Capture, SPDX `LicenseRef-MITNC-1.1`, source-available and not OSI open source; see [LICENSE](LICENSE)); IRON-derived files under `npu/iron_i8/` remain **Apache-2.0** (see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and [docs/third_party.md](docs/third_party.md)). Model weights are **not** included; see [docs/model.md](docs/model.md).

**Paper**: *Tandem: A Unified-Memory Dual-Engine Inference System for MiniMax-H3-Image on AMD Ryzen AI MAX+ 395* — [arXiv:2612.46549](https://arxiv.org/abs/2612.46549).

> **Status**: research / reference implementation. Verified on 20 prompts × 3 seeds × 1024²/2048² (120/120 runs, dual-engine at both resolutions), a 5-prompt SGLang cold-start subset (15 runs at 2048² + 7 runs at 1024²), cross-shape GEMM microbenchmarks, and matched-latent quality on the 2048² lighthouse plus the 5-prompt subset at both resolutions. 4K, batch>1, multi-concurrency, OOM paths, and W4A8 are **not yet verified**; bf16-reference quality is **out of scope** (no bf16 checkpoint evaluated).

## Highlights (2K, 6 steps, 5-prompt subset, 15 cold-start runs per engine)

| Metric (median) | Tandem (dual) | SGLang int8 convrot |
|---|---:|---:|
| Cold-start wall | **30.28 s** | 135.53 s |
| Denoise (6 steps) | **26.76 s** | 35.83 s |
| VAE decode | **1.60 s** | 3.67 s |
| Load/startup | **1.97 s** (load timers; 2.03 s 15-run median) | 95.0 s (non-generation) |

*Primary 2048² comparison: SGLang is the 15-run 5-prompt cold-start subset; Tandem is the 15-run raw-int32 subset. The two cold-start campaigns were run separately; `docs/benchmarks.md` reports medians and full ranges. Single-prompt lighthouse sensitivity (3 runs, same prompt/latent): Tandem 30.42 s wall / 26.98 s denoise / 1.66 s VAE (`paper/headline_raw/`) vs SGLang 125.92 s / 35.02 s / 3.40 s.*

*Load/startup definitions differ: Tandem is the sum of the overlapping TE encode (1.08 s incl. pinning) and DiT load (0.89 s) timers in the 3-run lighthouse validation (1.09 + 0.94 s = 2.03 s median over the 15-run subset); SGLang is per-run wall minus generation (median 95.0 s, range 60.4–109.0 s): Python startup/import, pipeline setup, weight loading, per-run setup/save, and shutdown. Wall time is authoritative.*

*Cold-start = fresh process from launch to PNG on disk with the OS page cache warm for both engines (the state after a previous run); SGLang still reads/copies weights into HIP allocations each run. A page-cache-cold Tandem run (earlier build) took 57.17 s at 2048² and 56.29 s total (56.9 s wall) at 1024² vs 28.6 s / 8.9 s warm; SGLang's first cold-cache 2048² run took 311.66 s including 47.3 s of JIT.*

At **1024²** (6 steps, direct 1024² generation with `min_generation_area=1024²`), Tandem dual (M=1280 NPU bucket) takes **8.94 s** wall / 6.81 s denoise / 0.33 s VAE (median of 15 runs) vs SGLang int8 cold-start **111.31 s** wall / 24.55 s denoise / 0.75 s VAE (median of 7 runs from the 1024² cold-start baseline; range 80.4–166.2 s): **12.46×** wall, **3.60×** cold-start denoise, **2.26×** VAE. SGLang's 1K wall is load/startup-dominated (non-generation 82.0 s median vs 95.0 s at 2048²), and its fresh-process denoise includes a one-time ~3.1 s AITer attention import/JIT (range 16.90–29.47 s, residual spread from host load); a reused-process diagnostic measured 8.33 s steady-state denoise, i.e., Tandem's 6.81 s is **1.22×** faster on compute alone. The 3.60× figure therefore characterizes the cold-start protocol, not steady-state compute; the 2K denoise ratio is **1.34×**. "Generated stage" is not a pure compute comparison: Tandem's `total_s` (8.63 s / 29.97 s at 1K/2K) includes load/TE/PNG, while SGLang's generated time (26.01 s / 41.40 s) excludes model load; use wall time for end-to-end and denoise/VAE for compute.

- **iGPU int8 GEMM**: 34.9–36.0 TOPS on H3 2K shapes in the cross-shape sweep (dedicated peak 40.7 TOPS on qkv); **NPU int8 GEMM**: resident-B for qkv/fc1 (25.8 TOPS on full qkv, padded M=4352; 24.7 TOPS unpadded M=4160; practical ceiling, 33.3 TOPS inner loop not reached by single-depth L1), streaming-B for out/fc2 (isolated N slices 16.2–23.0 TOPS wall, 18.0–25.7 kernel-only); **iGPU+NPU N-split co-execution**: in-model linear layers 51.5 TOPS effective (retention factors 95%/69% are design guidance from an earlier qkv kernel/split, not a strict bound for the release binary).
- **Attention**: 29.0 TF bf16 on the 2K attention microbenchmark (27.3 TF in-model; raw WMMA + online-softmax registers + S^T reduction + KT=32/16 warps + split prefetch; 51% of the 53.9 TF register-operand ceiling).
- **VAE**: 1.60 s decode in the 2K matrix (1.66 s in the 3-run lighthouse validation; bf16 GEMM 256×256 / 512-row big tile, tile-major weights, device memory, batch 9, WMMA attention+RoPE).
- **Component breakdown**: 2K denoise = 70.3% linear layers (51.5 TOPS effective) + 20.3% attention (27.3 TF) + 8.8% elementwise + 0.6% other/launch; reference estimates from separate measurements (25.1–27.0 s) bracket the measured 26.98 s single-prompt validation (26.75 s matrix median; 26.58 s profiled run) but are not a strict lower bound.
- **Quality**: Tandem output is bit-identical across repeated runs of a given build (raw-int32 lighthouse MD5 `326bea...`; an earlier bf16-output build was also bit-identical across six runs with MD5 `d2678d...`). SGLang exhibits two hash clusters (`1bdeb9...` baseline c1–c3 + later validation runs; `6902f189...` profiling run + two earlier runs; inter-cluster PSNR 31.62 dB), so its run-to-run variation is comparable to the 29.42 dB cross-implementation difference. Matched-initial-latent PSNR vs SGLang int8: 29.42 dB on the 2048² lighthouse (block median 40.19 dB; SSIM 0.966; LPIPS 0.035; 2.73% blocks below 20 dB), and 20.64/22.10 dB mean over the 5-prompt subset at 1024²/2048² (block median 24.85/28.95 dB; gradient correlation 0.66/0.59 vs 0.02/0.01 without latent matching; SSIM 0.769/0.805; LPIPS 0.145/0.171; same scene/composition, fine-detail differences amplified by the sampler; p20 at 2048² shows larger structural deviations). Quality is against SGLang int8 only; no bf16 reference is available. Dual-engine and iGPU-only outputs are bit-identical: the NPU writes raw int32 accumulators and the iGPU consumer applies `bf16((float)acc * xs * ws)` in fp32 (single rounding, arbitrary non-power-of-two `xs`); `dual-check` reports zero mismatches on all four M=512 projection slices, and end-to-end 1024²/2048² outputs have identical MD5.
- **Profiling**: single `H3_PROFILE=1` run 30.23 s wall / 26.58 s denoise vs the 3-run lighthouse median 30.42 s / 26.98 s (noise-level); SGLang baseline had no profiler enabled, and enabling it only added ~14.1 s trace export with compute stages unchanged.

Details: [docs/architecture.md](docs/architecture.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/model.md](docs/model.md).

## Repository layout

```text
engine/                 Rust workspace (tandem-core, tandem-npu, tandem-igpu, tandem-model, tandem-cli) + HIP/C++ sources
npu/iron_i8/            Custom int8 NPU GEMM design (resident/streaming B; IRON-derived, Apache-2.0)
npu/build_npu_*.py      Build NPU xclbin/insts for slices (requires IRON + AIE toolchain)
scripts/                pack_aligned.py, probe_395.sh, roofline_395.py, compare_images.py, eval_h3.py, quality_metrics.py, cross_shape_bench.py
benchmarks/             20-prompt set, cross-shape configs, SGLang subset script, legacy H3 concurrency microbenchmarks
docs/                   Architecture, build, model, benchmarks, third-party notices
paper/                  Analysis scripts, aggregated JSONL results, quality/output checks, benchmark configs
docker/                 Container prerequisites / run template
```

## Requirements

- AMD Ryzen AI MAX+ 395 (gfx1151 + XDNA2 NPU) for the full path; iGPU-only execution runs without an NPU device (`H3_DUAL=0` or `H3_BUILD` unset).
- ROCm 7.x (`hipcc`, `rocwmma`), Rust toolchain, Python 3.
- Building the engine requires XRT (the NPU bridge is linked even for iGPU-only runtime); building the NPU xclbin/insts additionally requires IRON and the AIE toolchain. Running iGPU-only does not require an NPU device. `/dev/accel/accel0`, `/dev/kfd`, `/dev/dri`; container with `--ipc=host --ulimit memlock=-1`.
- Model files: see [docs/model.md](docs/model.md).

## Quickstart

```bash
# 1) Build native bridges (HIP + XRT C ABI)
source engine/scripts/env.sh
bash engine/scripts/build_csrc.sh

# 2) Build Rust engine
cargo build --release --manifest-path engine/Cargo.toml
# binary: engine/target/release/tandem

# 3) Model: download aligned pack from ModelScope or build it locally
#    see docs/model.md (license: MiniMax-H3-Image Community License)

# 4) Run 2K / 6 steps / seed 42
engine/target/release/tandem generate \
  --model-dir /path/to/config \
  --dit /path/to/dit_aligned.safetensors \
  --te /path/to/te_aligned.safetensors \
  --vae /path/to/minimax_h3_image_vae_fp16.safetensors \
  --pdd /path/to/config/pdd_fused_heads.safetensors \
  --prompt "..." --width 2048 --height 2048 --seed 42 --out out.png
```

NPU dual-engine is enabled by default when `H3_BUILD` points to a build directory containing the NPU xclbin/insts; set `H3_DUAL=0` for iGPU-only. See [docs/build.md](docs/build.md).

## Model and license

- Weights are governed by the **MiniMax-H3-Image Community License Agreement**; this repository does **not** redistribute weights.
- ModelScope package: `sai200711242/MiniMax-H3-Image-Tandem-W8A8-Aligned` — includes `LICENSE`, `NOTICE`, `MODIFICATIONS.md`, `checksums.sha256`.
- Applicable Territory excludes the EU, UK, Republic of Korea, and USA; read the license before use.
- To rebuild the aligned pack from Comfy-Org's `pruned_int8_convrot` weights:

```bash
python3 scripts/pack_aligned.py minimax_h3_image_pruned_int8_convrot.safetensors dit_aligned.safetensors --align 256
python3 scripts/pack_aligned.py qwen3vl_32b_minimax_h3_int8_convrot.safetensors te_aligned.safetensors --align 256
```

## Tests and benchmarks

```bash
cargo test --release --manifest-path engine/Cargo.toml
engine/target/release/tandem gpu-selftest
H3_BUILD=/path/to/build engine/target/release/tandem dual-check
# dual-check returns non-zero on any mismatch; gpu-selftest returns non-zero on any tolerance violation.

bash scripts/probe_395.sh
python3 scripts/roofline_395.py --gemm qkv,4160,5376,21504,int8 --dual
python3 scripts/eval_h3.py --help
```

See [docs/benchmarks.md](docs/benchmarks.md) for the measurement protocol, ablations, and evaluation matrix.

## Limitations

- Single model (MiniMax-H3-Image), single hardware class (395); results are shape/version/config specific.
- Evaluated as single-request (batch size 1) cold-start latency; multi-request batching/serving throughput is out of scope.
- 4K, batch>1, concurrent requests, OOM/error paths and W4A8 are unverified.
- NPU path requires IRON/XRT; exact xclbin build depends on the local AIE toolchain.
- Not affiliated with or endorsed by AMD, MiniMax, or Xilinx.

## Citation

If you use Tandem or its artifacts, please cite the paper ([arXiv:2612.46549](https://arxiv.org/abs/2612.46549); accompanying source and analysis artifacts in `paper/`):

```bibtex
@misc{hu2026tandem,
  title         = {Tandem: A Unified-Memory Dual-Engine Inference System for {MiniMax-H3-Image} on {AMD Ryzen AI MAX+ 395}},
  author        = {Di Hu and Yige Xue and Xinwei Zheng and Shan Yang},
  year          = {2026},
  eprint        = {2612.46549},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2612.46549}
}
```

## Acknowledgements

AMD ROCm / rocWMMA / XRT / IRON; MiniMax for MiniMax-H3-Image; Comfy-Org for the int8 convrot weights; SGLang as the serving baseline.
