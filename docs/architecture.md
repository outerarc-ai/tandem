# Architecture

## Overview

```text
aligned safetensors (256B)
   │ mmap + hipHostRegister (zero-copy, one physical copy in unified memory)
   ├──────────────► iGPU (gfx1151, 40 CU)
   │                 int8 GEMM (BK=128, single-buffer LDS + reg staging, PAD=8, unroll2)
   │                 attention (raw WMMA + online softmax regs + S^T + KT=32/16 warps)
   │                 bf16 GEMM / VAE / TE / elementwise
   │
   └──────────────► NPU (XDNA2, 32 AIE)
                     int8 GEMM (resident-B qkv/fc1; streaming-B out/fc2;
                     raw int32 C, half-M drains); N-slice of qkv/fc1/fc2/out
```

The DiT linear layers are split along **N (output columns)** between iGPU and NPU:
the NPU writes raw int32 accumulators for its column range; the iGPU writes the remaining
columns as `bf16(acc * xs * ws)`. Both write into the same output buffer; downstream split
kernels apply the same single-rounding `bf16((float)acc * xs * ws)` epilogue to the NPU range.
No merge/copy kernel.

## DiT block (MiniMax-H3-Image)

- 50 blocks, hidden 5376, 56 attention heads × 128 = 7168, FFN intermediate 14336 (gated; fc1 outputs 2×14336).
- Linear shapes `[N,K]`: `qkv [21504,5376]`, `out [5376,7168]`, `fc1 [28672,5376]`, `fc2 [5376,14336]`.
- 2K image → M=4160; 6 steps → 300 block instances. An experimental per-row-tile pipeline (`H3_TILE_PIPE=1`) was slower on the 395 and is off by default.
- Elementwise kernels fuse modulation+rotation and SiLU+rotation; `silu_mul_rotq` uses a four-column vectorized 256-point Hadamard layout (`h256_rot4col`) that cuts barriers from 84 to 28 per row.

### iGPU int8 GEMM

- W8A8 ConvRot: weights int8 `[N,K]` + per-output-channel `ws` f32; activations per-row dynamic `xs`.
- Tile 128×256, 512 threads (16 warps 4×4), BK=128, single-buffer LDS (~52KB), register staging (6 int4/thread), PAD=8 (row stride 136B), `unroll 2`.
- Epilogue: int32 → f32 → `xs*ws` → bf16; can write V in transposed layout for attention.

### iGPU attention

- Raw WMMA builtin + `v16bf` fragments; online softmax keeps `m/l` in registers; computes `S^T = K·Q^T` to reduce row reductions to one `xor 16` shuffle.
- KT=32 keys/tile; double-buffered K/V; per-warp P buffer (stride 40) with `__syncwarp`; 16 warps → 256 Q rows/block; split prefetch of next K/V; V pre-transposed by GEMM epilogue.

### NPU int8 GEMM (resident-B for qkv/fc1, streaming-B for out/fc2)

- 32 AIE (4×8); memtile 512KB/column; L1 64KB/AIE; int8 8×8×8 mmul.
- Packed A/B in 8×8×8 microblocks; `B_MAX_SLOTS=8`, and B is resident in memtile when `k_iters <= B_SLOTS` and `units <= LOCK_MAX`; A is double-buffered; C is double-buffered and the NPU writes raw int32 accumulators (per-channel `ws` is embedded in the packed B stream and applied by the iGPU consumer).
- Raw int32 doubles the C element width, so each row-block is drained as two half-M objects (`C_SPLIT=2`, chunk 256, `C_DEPTH=2`); the memtile C footprint stays at the bf16-output size and the 7 resident B slots for `kt=768` are preserved. `C_DEPTH=1` can hang with resident B.
- qkv/fc1: K=5376 = 7×768 → 7 k-tiles fit in 8 slots, so B is full-K resident (23.0/22.6 TOPS isolated wall; 25.8 TOPS full-qkv is the practical ceiling—the 33.3 TOPS inner-loop ceiling is not reached by single-depth L1). out/fc2: K is padded to a 768 multiple (7168→7680, 14336→15360) with zero-filled A/B columns; 10/20 k-tiles exceed the 8-slot budget, so B streams per k-tile with `m_chunk=1` (16.2/17.1 TOPS isolated wall). At 1024², `seq_len=1088` is padded to M=1280 (17.6% padding).
- Single xclbin config across projections (`kt=768`) avoids per-block context switches. Packed B is built asynchronously on a background thread and overlapped with load/TE/first step.

### Dual-engine scheduling and shape buckets

- NPU instruction streams are shape-specialized (M padded to 256; out/fc2 K padded to a multiple of the 768-element k-tile). The engine keeps an explicit bucket table: `M=1280` (1024², `seq_len=1088` padded to 1280) and `M=4352` (2048², `seq_len=4160` padded to 4352), each with calibrated N splits (both use qkv 7168, fc1 9472, fc2 1536, out 1408 columns to the NPU).
- Plan selection is explicit: `Dual` only on an exact bucket match with rows ≥ `H3_DUAL_MIN_ROWS` (default 1024), `H3_BUILD` set, and all four instruction streams present. If `H3_BUILD` is unset or rows are below the threshold the engine runs iGPU-only silently; a missing bucket/stream or NPU init failure logs the reason. Exact matching avoids wasting time on zero-padded rows; larger buckets are not used as fallbacks, and per-bucket splits are table-driven/calibrated offline rather than auto-tuned at runtime (deterministic, no timing jitter; a 1K sweep showed changes within noise).
- Contention-aware rebalance: retention ~95% (iGPU) and ~69% (NPU) measured on the qkv shape under concurrency with an earlier kernel/split (shared UMA fabric and SoC power/thermal envelope; we did not measure power or clocks directly, and the combined traffic is far below the 212 GB/s DRAM limit); splits are chosen so both finish together (formula in `scripts/roofline_395.py --dual`). These factors are design guidance, not a strict bound for the release binary.
- The NPU writes raw int32 accumulators and the iGPU consumer kernels apply `bf16((float)acc * xs * ws)` in fp32, the same operation and evaluation order as the iGPU GEMM epilogue. This single-rounding path is bit-exact with iGPU-only for arbitrary (non-power-of-two) per-row `xs` and per-channel `ws`: `dual-check` reports zero mismatches on all four M=512 projection slices (qkv/out/fc1/fc2, including split consumers), and end-to-end dual and iGPU-only outputs have identical MD5 at 1024² and 2048². Each path is bit-identical across repeats.
- `H3_DUAL=0` disables NPU; missing buckets/streams or NPU init failures fall back to iGPU-only with a logged reason. `H3_QKV_N`, `H3_FC1_G`, `H3_FC1_U`, `H3_FC2_N`, `H3_OUT_N` override splits for calibration diagnostics only (the matching NPU stream must exist).

### TE / VAE

- TE: GPU pipeline with fused qk-norm+RoPE, causal GQA attention, swiglu; persistent pinned buffers; no per-linear sync.
- VAE: bf16 GEMM 256×256×32 / 512 threads, tile-major weights `[n/256][k/32][256][32]`, device `hipMalloc` memory, 512-row big kernel for M≥512, batch 9; WMMA attention with RoPE fused into qkv.
- VAE output is kept bit-identical across optimization steps as a correctness gate.

## Memory and weight loading

- `pack_aligned.py` pads header/gaps to 256B; tensor names/dtypes/shapes/payload unchanged.
- `mmap` + `hipHostRegister` avoids a second 48GB copy; measured overlapping TE/DiT load timers total 1.97 s in the 3-run lighthouse validation (1.08 s TE encode incl. pinning + 0.89 s DiT load; 2.03 s median over the 15-run subset; vs ~95 s non-generation time for the Python/SGLang path, median of 15 cold-start 2K runs).
- High-arithmetic-intensity DiT int8 weights stay pinned host (also shared with NPU via XRT userptr); low-AI VAE bf16 weights/scratch use device memory.

## Source map

| Path | Role |
|---|---|
| `engine/crates/tandem-core` | bf16, safetensors, int8 pack/format, tokenizer, PNG |
| `engine/crates/tandem-igpu` | HIP bridge (rotate+quantize, int8 GEMM, attention, DiT/VAE ops) |
| `engine/crates/tandem-npu` | XRT C ABI bridge (context, BO, userptr, GEMM) |
| `engine/crates/tandem-model` | DiT/TE/VAE models, dual-engine scheduler |
| `engine/crates/tandem-cli` | `tandem` CLI: generate, benches, selftests |
| `engine/csrc` | `igpu_kernels.hip`, `npu_bridge.cpp`, uuid stub |
| `npu/iron_i8` | IRON-derived int8 GEMM design/op/kernels |
