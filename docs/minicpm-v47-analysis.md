# MiniCPM-V 4.7 35B-A3B on AMD 395: architecture and Tandem migration analysis

Status: Phase 1 analysis (2026-12-28). Branch: `feat/minicpmv47-backend`.
Target checkpoint: `OpenBMB/MiniCPM-V-4.7-35B-A3B-int4` (official compressed-tensors INT4 W4A16, group 128, symmetric).
Reference baseline: upstream SGLang `MiniCPMV4_7` (`sgl-project/sglang#41993`), MiniCPM-V 4.7 35B-A3B, INT4 W4A16.

## 1. Model architecture (from config.json + SGLang implementation)

### Text backbone: Qwen3.5-MoE hybrid

| Item | Value |
|---|---|
| hidden size | 2048 |
| layers | 40; `layer_types`: 30 `linear_attention` (Gated DeltaNet) + 10 `full_attention` (layer 3, 7, ..., 39; every 4th) |
| full attention | 16 q heads, 2 kv heads, head_dim 256; q scope includes output gate (`attn_output_gate=True`, q projection 32x256); qkv out 9216, o_proj 4096→2048; partial rotary 0.25, theta 1e7; canvas M-RoPE section [11,11,10] |
| Gated DeltaNet | key heads 16 ×128 (K dim 2048), value heads 32 ×128 (V dim 4096), conv kernel 4, conv_dim = 2×2048+4096 = 8192; `in_proj_qkvz` [12288, 2048], `in_proj_ba` [64, 2048], `out_proj` [2048, 4096]; FP32 `A_log`/`dt_bias` |
| MoE | 256 experts, top-8 per token, `moe_intermediate_size=512`; 1 shared expert (`shared_expert_intermediate_size=512`) + router `mlp.gate` [256, 2048] + `shared_expert_gate` |
| norms/act | GemmaRMSNorm eps 1e-6; SiLU gated MLP |
| vocab / ctx | 248144 / 262144; `tie_word_embeddings=False`; `mtp_num_hidden_layers=1` |
| dtype | BF16 parameters except quantized routed experts |

Per-layer parameter counts (analytic):
- routed experts: 256 × (2×512×2048 + 2048×512) = **805.3M params/layer**; ×40 = **32.21B**
  (~91.5% of the 35.2B model; active = 8 × 3.146M × 40 = **1.006B params/token**).
- full-attention layer: qkv [9216,2048] 18.87M + o_proj [2048,4096] 8.39M ≈ 27.3M; ×10 = 0.273B.
- GDN layer: in_proj_qkvz [12288,2048] 25.17M + out_proj [2048,4096] 8.39M ≈ 33.7M; ×30 = 1.011B.
- shared expert + gate: 40 × ~3.67M = 0.147B; embed + lm_head = 2 × 0.508B = 1.016B.
- non-routed total ≈ **2.45B BF16 params (~4.9GB)**.

### Vision tower (SigLIP + canvas M-RoPE + merger)

- 27 layers, hidden 1152, 16 heads, intermediate 4304, image_size 980, patch 14, window_kernel_size [2,2],
  `insert_layer_id=6`, `drop_vision_last_layer=False`, downsample_mode 16x, merge_kernel 2x2, merger_times 1.
- Mixed 4x/16x visual token compression; up to 9 tiles for high-resolution input; single-image / multi-image / video.
- All vision tower, merger, lm_head weights are BF16 (`quantization_config.ignore`, 168 + 2 + 1 names).

### Official INT4 W4A16 checkpoint

- `quantization_config`: compressed-tensors `pack-quantized`, int4 symmetric group_size=128, no activation quant.
- `ignore` (621 names): **all** vision tower (168), merger (2), lm_head (1), and **all text non-expert linears** (450).
  Therefore **only routed MoE experts are INT4; ~2.45B non-expert params stay BF16**.
  (450 = 30 GDN layers × 12 + 10 full-attention layers × 9.)
- Checkpoint size 22.65GB: shard1 20.01GB + shard2 2.61GB (16.1GB int4 expert payload + ~0.5–1.0GB group scales + ~4.9GB BF16 non-expert + norms/other).
- **bs=1 bandwidth implication**: per-token active bytes ≈ routed 8 experts INT4 (~0.5GB) + dense BF16
  (GDN/attention/shared expert ~3.9GB + lm_head ~1.0GB + small) ≈ **~5.4GB/token** → at ~200GB/s LPDDR5X
  the theoretical floor is ~35–40 tok/s (vs llama.cpp Q4_K_M all-quantized 64 tok/s). This is the single most
  important root cause to validate with actual tensor byte counts and profiler. It also points to a separate
  395-specific opportunity: a mixed-precision pack (e.g. dense int8/W4 + quality gate) in Tandem, while keeping
  official INT4 as the fair SGLang baseline.

## 2. SGLang execution path (upstream/main c4e9d3a9e8, 2026-12-28)

- `MiniCPMV4_7ForConditionalGeneration` = `vpm` (SigLIP) + `resampler` (merger) + `Qwen3_5MoeForCausalLM`.
- Multimodal processor `minicpmv4_7.py`: canvas M-RoPE (`mrope_section [11,11,10]`), thumbnail + slices up to 9 tiles,
  image/video token padding.
- GDN hybrid attention: `Qwen3_5GatedDeltaNet` + `RadixLinearAttention`; requires
  `--mamba-radix-cache-strategy extra_buffer`; GDN kernels under `layers/attention/linear/kernels/` (Triton / AITER / FlyDSL / CuteDSL).
  On gfx1151 default `SGLANG_USE_AITER=0`, so Triton GDN path; relevant known workspace issue: gfx115x packed GDN input-proj row padding (PR #60189).
- INT4 MoE path on ROCm: `CompressedTensorsConfig.get_moe_scheme` detects W4A16 (`pack-quantized` int4 symmetric, no act quant)
  and on HIP returns **`CompressedTensorsWNA16TritonMoE`** (`MoeRunnerBackend.TRITON`, `use_int4_w4a16=True`)
  in `moe_runner/triton_utils/fused_moe.py` (generic Triton WNA16 MoE kernel). Dense layers are not quantized by
  this checkpoint, so they execute normal BF16 GEMMs.
- MiniCPM-V 4.7 cookbook notes: INT4/FP8 repos lack `processing_minicpmv4_7.py`; use
  `--tokenizer-path openbmb/MiniCPM-V-4.7-35B-A3B` (or local `/models/MiniCPM-V-4.7-35B-A3B-tokenizer` copy of config/tokenizer files).
- Expected baseline bottlenecks to measure: cold-start/loading 22.65GB through PyTorch/Triton; per-token BF16 dense
  weight reads; generic Triton WNA16 MoE kernel (no gfx1151 tuned `E=256, intermediate=512` config yet; compare with
  prior Qwen4 E=256 PR #60817); Python/host scheduling; GDN Triton kernels; lm_head BF16.

## 3. Migration assessment: H3/Tandem optimizations → MiniCPM-V 4.7

| H3/Tandem optimization | Transfer to MiniCPM-V 4.7 | Assessment |
|---|---|---|
| 256B-aligned safetensors pack + `mmap` + `hipHostRegister` zero-copy | **High**: apply to 22.65GB INT4 experts + BF16 dense pack; keep lossless `--restore` | Direct cold-start/load win; low risk; first implementation step |
| iGPU int8 W8A8 ConvRot GEMM + WMMA attention | **Partial**: kernels are int8-specific; MiniCPM INT4 is W4A16 (dequant to BF16) and dense is BF16. Need new W4A16 group-dequant GEMV/GEMM + BF16 GEMM + GDN/full-attn decode kernels | Reuse infrastructure/build/launch patterns, not the H3 kernels verbatim |
| NPU int8 GEMM + raw int32 C → shared XRT userptr → iGPU single-rounding consumer | **Low/conditional**: official INT4 requires W4A16/bf16, NPU has int8 mmul only. Possible only via a separate int8 W8A8 dense/expert path or prefill int8 variant; at bs=1 decode both engines share LPDDR bandwidth, so N-split gives little/no bandwidth gain | Do not assume NPU speedup; evaluate after baseline/profiling; may be a prefill/quality-gated variant |
| N-split dual-engine scheduler | **Not directly applicable** to INT4 expert routing/gather; possible for dense BF16/int8 projections only | Reuse scheduler abstractions/timing, not the H3 bucket/split table |
| Cold-start/stage timing + medians/ranges + deterministic gates | **High**: adopt same methodology (separate load/TE/vision/prefill/decode; cold vs warm; token-for-token determinism) | Immediate |
| Dual/iGPU bit-exact single-rounding consumer | **High** if we build any dual/int8 path; for INT4 path need exact dequant arithmetic contract | Use as correctness gate |
| SigLIP ViT on NPU? | Prior workspace `npu-igpu-coexec-395` measured NPU ~6× slower than iGPU on ViT shapes (bf16); MiniCPM 4.7 vision tower is similar 27-layer SigLIP 1152/4304 | Keep vision on iGPU first; revisit only with evidence |

## 4. Best entry points (recommended order)

1. **Spec / baseline first (current Phase 1)**: finish INT4 download/integrity; run SGLang 4.7 INT4 on 395 with
   `--mamba-radix-cache-strategy extra_buffer` + tokenizer path; measure cold load, TTFT, bs=1 decode tok/s,
   memory, and profiler breakdown; verify W4A16 Triton MoE + GDN work on gfx1151; record any blockers.
2. **Tandem crate skeleton**: add `crates/tandem-minicpm` backend (new, opt-in; existing H3 crates untouched) with:
   - `pack_int4.rs`: parse compressed-tensors W4A16 group128 experts + BF16 dense into Tandem aligned pack (256B);
   - `load`: mmap + hipHostRegister zero-copy; measure load vs SGLang.
   - `layers/`: RMSNorm, RoPE/M-RoPE, GDN (conv1d + delta rule + state cache), full attention (GQA, 10 layers),
     MoE router/top-8 + shared expert + W4A16 expert GEMV/GEMM, lm_head/sampling.
   - text-only generate CLI first; then SigLIP vision tower + multimodal prefill.
3. **Calibrate & optimize** against SGLang at matched tokenizer/temperature/prompt:
   - cold-start load; bs=1 decode tok/s; TTFT/prefill; memory; then bs sweep;
   - root-cause each gap with stage/kernel timings; only then decide whether NPU/mixed-precision variants add value.
4. **Optional 395-specific mixed-precision arm** (flagged separately): if profiling confirms BF16 non-expert reads
   dominate bs=1 decode, quantize dense layers to int8/W4 with quality gate vs official INT4/BF16 and report as a
   second arm (not silently mixed with official INT4 baseline).

## 5. Open questions / risks

- Does SGLang's `CompressedTensorsWNA16TritonMoE` + `use_int4_w4a16` load and run correctly on gfx1151? Need `--quantization` / compressed-tensors version check and logs.
- GDN Triton kernels on gfx1151: correctness/perf; may need `--mamba-radix-cache-strategy extra_buffer`, attention backend, and gfx115x padding fixes.
- Full engine scope is large (MoE routing + GDN + full attention + vision). Phase 1 must not promise full end-to-end
  parity before baseline/profile; prioritize text-only decode + zero-copy load as first measurable milestones.
- "All metrics better than SGLang" is a hypothesis; depends on SGLang baseline numbers. Commit only to measured,
  reproducible comparisons with same checkpoint/tokenizer/prompt, and report negative results.
