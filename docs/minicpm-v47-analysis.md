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

## 6. Measured baseline and entry-point analysis on 395 (2026-12-28)

Environment: Ryzen AI MAX+ 395 (gfx1151 iGPU, XDNA2 NPU), ROCm 7.2.4, torch 2.9.1, Triton 3.7.0, SGLang
upstream `c4e9d3a9e8`; model `OpenBMB/MiniCPM-V-4.7-35B-A3B-int4`; task evidence under
local task artifacts (`output`, `logs`, `profile`, `scripts`).

### 6.1 Weight bytes and bs=1 decode floor

Exact accounting (headers only, 93,232 tensors, 22.611 GB payload):
- routed experts INT4 payload 16.106 GB + aux 0.504 GB (per expert 1.622 MB, per layer 415.3 MB);
- BF16 non-expert text: GDN 2.023 GB, full attention 0.545 GB, shared expert + router 0.294 GB;
- `lm_head` 1.016 GB, `embed_tokens` 1.016 GB (per token reads one row = 4 KB), vision 1.045 GB, merger 0.061 GB.
- **Active weights per token = 4.398 GB** (experts 8/256 519 MB + dense BF16 2862 MB + `lm_head` 1016 MB) plus
  ~120 MB GDN state traffic (60 MB read + write).
- Roofline on weights: 180/200/212/241 GB/s -> 40.9/45.5/48.2/54.8 tok/s. SGLang measures 25.1 tok/s ~ effective
  112 GB/s (56% of 200 GB/s). Dense BF16 + `lm_head` are 88% of bytes; **the first opportunity is reaching the
  bandwidth roof on the existing bytes**, then (separately, quality-gated) shrinking dense BF16.

### 6.2 SGLang baseline and profiler decomposition

- Startup (warm page cache): `load_weight` 22.7 s (cold 68.1 s), KV allocation 47.1 s, `scheduler_e2e` 175.7 s,
  decode CUDA graph capture 52.2 s (~4 min to ready).
- bs=1 text: TTFT 78 ms, decode **25.1 tok/s** (1024-token context 25.4 tok/s); bs=2/4 aggregate 47.4 / 89.5 tok/s;
  prefill 1171 tokens 0.646 s (~1813 tok/s), 9222 tokens 5.73 s.
- Images: 448x448 (64 image tokens) TTFT 0.27 s; 980x980 (320 image tokens) first run 3.0 s, steady 0.55 s
  (new-shape Triton JIT in the first run).
- Decode step (median, 39.86 ms wall / 37.80 ms kernels):
  - BF16 dense GEMM (hipBLASLt) **24.22 ms (60.8%)**, 3.876 GB -> 160 GB/s; `lm_head` single kernel 4.64 ms (219 GB/s);
  - W4A16 Triton MoE `fused_moe_kernel_gptq_awq` **11.30 ms (28.3%)**, 80 launches/step, ~47 GB/s effective;
  - GDN 0.82 ms, MoE aux 0.80 ms, norms 0.30 ms, full attention 0.05 ms, gaps 2.08 ms.
- Prefill step (1171 tokens, 620.8 ms): MoE 325.8 ms (52.5%, ~51 GB/s), dense 145.2 ms (23.4%), GDN chunk 102.1 ms,
  full attention 13.8 ms, aux 14.1 ms, norms 8.6 ms. GDN/attention are not the decode bottleneck.

### 6.3 iGPU microbenchmarks

- Streaming read roof: 227-233 GB/s (Triton), 207 GB/s copy (r+w).
- BF16 dense GEMV M=1: `torch.mv` is 1.5-3x faster than `F.linear` on gdn/qkv/lm_head; full 40-layer + `lm_head` pass
  (3.876 GB) = 28.0 ms eager (138 GB/s). SGLang's `lm_head` reaches 219 GB/s, so ~200+ GB/s is attainable per shape.
- W4A16 expert GEMV prototype (Triton, `[E,N,K/2]` uint8 runtime layout, exact vs reference): all 40 layers x 8 experts
  = **4.95 ms** (105 GB/s) vs SGLang 11.30 ms (**2.28x**), with unoptimized byte loads; roof ~2.3 ms at 230 GB/s.
- **Layout fact**: checkpoint `weight_packed` I32 `[N, K/8]` little-endian bytes are already the runtime uint8
  `[N, K/2]` row layout (low nibble = even k, high = odd k, zero point 8); no transpose/bit shuffle is required.
  `weight_scale` is BF16 `[N, K/128]`. SGLang's load-time transposes only return to this original byte order.
- Original shards are misaligned: `data_start` 12,013,528 / 1,016,408, and every tensor in shard 1 has
  `absolute_offset % 16 == 8`. An aligned pack only needs header/small-tensor padding (payload sizes are 256B
  multiples); offline merged projections (`in_proj_qkv+z`, `q/k/v`, shared `gate/up`) can also be baked in.
- Zero-copy prototype (`mmap` + `hipHostRegister`): **0.087 s for 20.0 GB + 0.013 s for 2.6 GB**, GPU streaming read
  through the pinned mapping **223-230 GB/s**, warm host first touch 0.46 s; cold single-thread fault 100.7 s + 21.1 s
  (disk/page-fault path, parallel loader needed like SGLang's multi-thread load). vs SGLang warm load 22.7 s + 4 min
  startup: deterministic startup win.

### 6.4 NPU + iGPU co-execution (measured on MiniCPM shapes)

- NPU bf16 GEMM (IRON, M=1024): 4.26 TF at K2048/N12288, 4.33 TF N9216, 4.94 TF K4096/N2048, 5.21 TF N1024; iGPU
  23.4-26.1 TF -> **NPU 5-6x slower**. NPU GEMV 43.6-44.3 GB/s vs iGPU mv 115-151 GB/s. Expert M=64 is rejected
  (`M must be a multiple of 256`); expert split on NPU is structurally negative (also prior S5.3/S7 evidence).
- Interleaved N-split A/B on dense prefill:
  - M1024 K2048 N12288 (NPU N=2048): iGPU solo full 2474 us -> split 2082 us (-15.9%); with NPU running, iGPU split
    slows to 2550 us (+22.5%); steady max(2550, 1747) -> **0.97x vs iGPU solo full**.
  - M1024 K2048 N9216 (NPU N=1536): solo full 1588 us -> split 1270 us; concurrent iGPU split 1606 us (+26.5%);
    steady -> **0.99x**.
  - The offload saving is cancelled by ~22-26% iGPU slowdown whenever the NPU is active on the same workload.
- Decode contention: iGPU dense pass 29.4-30.6 ms solo -> **50.5-57.0 ms (+1.8-1.9x)** with a sustained NPU GEMM loop
  (both N=4096 and N=512); CPU-spin control only +7.6%; clocks are higher, not lower (sclk median 1413 vs 820 MHz,
  max 2243 vs 1871; power 87.0 vs 62.5 W) -> shared memory/DMA/runtime contention rather than downclocks.
  First post-idle NPU dispatch can show 125-155 ms outlier latency.
- Tandem int8 kernels on MiniCPM shapes (`tandem igpu-bench` / `npu-bench`, iron_i8 out_i32):
  - iGPU int8: M1024 K2048 N12288 28.7-29.4 TOPS, N9216 32.1 TOPS, K4096/N2048 25.8 TOPS, M64/N1024 3.2 TOPS,
    M=1 GEMV only ~100 GB/s (0.20 TOPS);
  - NPU int8: M1024 K2048 N12288 wall 2.87 ms / kernel 2.21 ms = 17.9 / 23.3 TOPS; N=2048 0.66 / 0.54 ms =
    13.0 / 16.0 TOPS.
  - Implication: only a **quality-gated dense W8A8 variant** could make NPU intra-op interesting (prefill N-split
    ~1.2-1.5x theoretical after contention, needing lower-contention dispatch), never decode (W4A16 not native to NPU;
    int8 unpack doubles bytes; NPU GEMV 44 GB/s) and never the vision tower (prior S12: ~6x slower).

### 6.5 Revised entry points and Phase 2 plan

1. **Aligned zero-copy pack + offline merge** (certain win): 256B-aligned pack, merged GDN/attn/shared projections,
   keep original nibble bytes; runtime `mmap + hipHostRegister` (0.1 s / 22.6 GB, 223-230 GB/s). Lossless `--restore`.
2. **Text-only decode prototype (bs=1)**: BF16 dense GEMV (vectorized HIP, target 200+ GB/s for 3.876 GB ->
   ~18-19 ms), vectorized W4A16 expert GEMV (one launch per layer over 8 experts, target 3-5 ms -> roof 2.3 ms),
   GDN/full-attn/aux lightweight (total ~2 ms today). Acceptance: token-for-token parity with SGLang greedy output,
   step <= 25 ms (**>= 40 tok/s**, roofline 44.3 tok/s @ 200 GB/s), then bs=2/4 sweep.
3. **Vision tower on iGPU** (SigLIP 27 layers + canvas M-RoPE, no NPU): eliminate new-shape JIT (3.0 s -> steady
   0.55 s) and optimize high-res slice prefill; target stable low TTFT for 448/980 images.
4. **Optional quality-gated dense int8/W4 arm** (reported separately from official INT4): halves dense+lm_head bytes
   toward ~60-70+ tok/s decode with a custom int8 GEMV; only then re-evaluate NPU int8 prefill N-split.
5. **NPU boundary**: keep NPU out of decode, expert GEMM and vision; request-level dual-engine (prior task) remains
   the only broadly positive NPU role but needs a separate model/weight copy and is outside the same-checkpoint
   official INT4 comparison.

### 6.6 Code skeleton added

`engine/crates/tandem-minicpm` (opt-in workspace member, no H3 crate/CLI behavior changed):
- `config.rs`: MiniCPM-V 4.7 35B-A3B constants, layer pattern (10 full attention / 30 GDN), projection widths
  matching checkpoint tensors (qkv 9216, gdn qkv 8192, z 4096);
- `accounting.rs`: tensor classification and `active_decode_bytes` (top-8/256 experts + dense + lm_head + embed row);
- `w4a16.rs`: nibble unpack (zero point 8), checkpoint I32 -> runtime uint8 layout equivalence, group-128 BF16 scale
  dequantization, reference GEMV oracle, 256B alignment check.
- Verified on remote: H3 original 19 tests + 8 new tests = 27 passed; native HIP/XRT bridge and release binary build.

## 7. Round-2: register/cache-level co-execution findings (2026-12-29)

Motivation: re-examine where NPU and iGPU can cooperate from the local-memory/cache hierarchy (NPU L1 64KB/core,
memtile 512KB/column, `B_MAX_SLOTS=8`; iGPU LDS 64KB/CU, 32MB cache; both share LPDDR5X ~230GB/s).

### 7.1 Contention root-cause correction

- Earlier negative N-split (`IRON GEMM` bf16, 22-26% iGPU slowdown; dense decode pass 29->51-57ms) is a property of
  IRON's **bfp16-emulated bf16 GEMM** path on NPU2 (`emulate_bf16_mmul_with_bfp16=True` default; disabling it is
  slower: 2.93 vs 5.24 TF at M=1024,K=2048,N=4096). Re-testing with GPU-only probes:
  - IRON bf16 loop: Triton streaming read 239.5 -> 165.9 (N=512) / 140.5 (N=4096) GB/s; dense CUDA-graph replay
    30.2 -> 52.6 / 56.4 ms (graph == eager, so GPU-side contention, not launch gaps).
  - Tandem int8 `iron_i8` resident-B loop (sync_bo=0, Rust harness): streaming read 227.5 -> 235.3 / 228.6
    (after 233.2) GB/s; dense graph 29.35 -> 30.36 / 31.64 ms (after 30.45); eager unchanged -> **no destructive
    contention**.
- Cause consistent with dataflow: Tandem int8 keeps B resident in memtile for the slab and reads ~60GB/s average at
  most (B 26MB + A re-fetch 48MB + C int32 50MB per 2.05ms call for M1024 K2048 N12288), while bf16 emulation has
  low compute efficiency and much higher per-flop operand movement/occupancy. Exact bf16 microarchitectural mechanism
  not isolated with counters (open).

### 7.2 Dense int8 co-execution (Tandem int8 kernels, M=1024 K=2048)

- Solo iGPU: N=12288 1.38-1.52ms (33.9-37.3 TOPS), N=10240 1.15, N=8192 0.978, N=7168 0.844, N=4096 0.548.
- Solo NPU: kernel/wall (sync_bo=1): N=2048 0.434/0.558ms, N=4096 0.760/1.000, N=5120 0.919/1.210,
  N=8192 1.414/1.852, N=12288 2.050/2.736; kernel 19.8-25.1 TOPS. sync_bo=0 (engine default) removes ~0.2-0.25ms
  per-call BO sync.
- N-split coexec (sync_bo=0, paired session): solo full 1.379-1.425ms; best balanced split 4608/7680: iGPU
  0.828-0.846ms, NPU 0.919-0.920ms -> steady 0.920ms = **1.54x** (4096/8192 ~1.46x; 4352/7936 ~1.41x).
  Near-additive compute (iGPU 34-39 + NPU 20-23 TOPS) with ~0-10% iGPU interference.
- M scaling with 4096/8192 split: M=256 full 0.437 -> steady 0.373 (1.17x); M=512 0.780 -> 0.566 (1.38x);
  M=1024 1.480 -> 1.018 (1.45x); M=2048 2.633 -> 2.064 (1.28x, split not rebalanced).
- Effective cooperation level: **compute-bound native-int8 GEMM with memtile-resident B and large M (prefill)**.

### 7.3 Multiple experts on NPU (int8)

- Per-expert prefill shapes: gate/up (K=2048,N=1024): NPU kernel 6.97 TOPS (M256) / 11.2 (M512) vs iGPU int8
  8.4-11 TOPS -> near parity. down (K=512,N=2048): NPU 3.6/5.2 TOPS vs iGPU 8.7/10.1 -> NPU 2-3x slower.
  NPU requires M multiple of 256 (M=64 rejected; 2K prompt m_e~64 -> 4x padding; 8K m_e~256 fits).
- "Merge top-8 experts into one fat GEMM" algebra is exact for bs=1 decode (all experts share x): gate_up
  concatenated along N to N=8192, down along K to K=4096 (routing weights folded into h_e). Measured NPU padded
  M=256: merged gate_up wall 0.843ms (kernel 0.607ms), merged down wall 0.437ms (kernel 0.337ms) -> 1.28ms/layer
  vs iGPU W4A16 prototype 0.124ms/layer (~10x slower). Reasons: M=1 padded to 256, NPU GEMV bandwidth ~44GB/s,
  16.8MB concatenated int8 B > 4MB memtile, and static DMA streams cannot gather the dynamic top-8 expert tensors
  (runtime gather would add a 12.6MB/layer copy). Decode merge on NPU is structurally negative.
- Expert prefill split (estimate from per-shape rates): with a W8A8 expert variant and M_e>=256, assigning ~40-50% of
  gate/up experts and ~20% of down experts to NPU gives a potential ~1.3-1.55x on the expert part (not yet measured
  end-to-end); requires 2x expert weight bytes and NPU prepacked-B copy/format.

### 7.4 INT4 -> NPU conversion fidelity and paths

- No native int4 GEMM in IRON operators; `dequant` is a separate int4+scale->bf16 pass (writes 2x bytes); FLM's
  q4nx fused int4 projection exists only in Gemma4-specialized prebuilt kernels (no MoE/dynamic routing/shape
  parameterization; ~4-5 TF effective estimate from FLM 1B). NPU2 bf16 is bfp16-emulated at ~5 TF vs iGPU 23-26 TF.
- Actual checkpoint probe (12 expert tensors): per-row group-scale max/min median 1.37x; int4->per-row int8 weight
  rel L2 median 0.661%; simulated W8A8 GEMM output rel L2 median 1.03% (max 1.43%).
- Dense BF16->W8A8 probe (5 tensors): weight rel L2 median 0.99% (row max 3.31%); simulated W8A8 output rel L2
  median 1.93% (max 2.92%, activation outliers) -> needs Hadamard rotation / group scaling + full quality gate;
  never silently mixed into the official INT4 baseline.
- Group-128 scales (16 per row) cannot be applied by NPU's per-row epilogue: options are (a) lossy per-row int8
  requant, (b) 16 K-group partial GEMMs + fp32 scaled accumulation (16x dispatches/partials), or (c) custom AIE
  in-core unpack+scale (no generic operator; FLM q4nx precedent only).

### 7.5 Updated plan

1. Official INT4 baseline stays entirely on iGPU (zero-copy pack, BF16 GEMV, vectorized W4A16 expert GEMV).
2. NPU/iGPU cooperation is reserved for a **quality-gated W8A8 prefill variant**: dense N-split coexec (measured
   1.4-1.6x on GEMM with Tandem int8 resident-B), plus whole-expert assignment for MoE at M_e>=256 (potential
   1.3-1.55x, needs end-to-end validation); decode and vision remain on iGPU.
3. New tool `tandem-minicpm` binary `minicpm_coexec` (npu/igpu/coexec modes with epoch/duration/sync-bo) added for
   these experiments; tests remain 27 passed; no H3 crate/CLI change.
