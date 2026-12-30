# Qwen3.5-35B-A3B W8A8 engine (`tandem-qwen35`)

Dedicated text-only W8A8 inference path for **Qwen3.5-35B-A3B** (hybrid Gated
DeltaNet + full attention, 256-expert top-8 MoE) targeting AMD Ryzen AI MAX 395
(`gfx1151`, unified memory).

## Scope

- `engine/csrc/qwen35_engine.hip` + `q35_{common,dense,moe,gdn_attn,mtp}.inc`:
  HIP kernels for int8 dense/MoE, GDN recurrence, full attention, int8 LM head.
- `engine/crates/tandem-qwen35`: Rust FFI wrapper and `qwen35_engine` example CLI.
- Optional NPU N-split for large-T GDN QKV/Z projections (`TANDEM_Q35_NPU=1`,
  `TANDEM_Q35_NPU_BUILD=...`).
- Continuous batching (up to 16 slots), batched short-prompt prefill, and
  optional MTP speculative decode with adaptive draft length.
- `engine/crates/tandem-minicpm`: additive MiniCPM-V 4.7 research/accounting
  crate with W4A16 layout helpers; no existing H3-Image crate depends on it.

## Build

```bash
bash engine/scripts/build_csrc.sh
cargo build --release --manifest-path engine/Cargo.toml --bin qwen35_engine
```

## Runtime inputs

- Packed int8 weights: `TANDEM_Q35_PACKED=/path/to/qwen35_i8_packed.bin`
  (built from the W8A8 safetensors shards; optional blocked layout for prefill)
- Int8 per-row LM head: `TANDEM_Q35_LMHEAD_Q8=/path/to/qwen35_lmhead_i8.bin`
- Optional MTP: `TANDEM_Q35_MTP_Q8` / `TANDEM_Q35_MTP_PACKED`
- Optional NPU: `TANDEM_Q35_NPU=1`, `TANDEM_Q35_NPU_BUILD=...`
- Diagnostics: `TANDEM_Q35_PROFILE=1` (event profiler), `TANDEM_Q35_DUMP_DIR=...`
- The packed/weight files are local artifacts and not part of this repository.

## C API summary (`libtandem_qwen35.so`)

- Lifecycle: `tandem_qwen35_create`, `tandem_qwen35_destroy`, `tandem_qwen35_backend`
- Single request: `tandem_qwen35_generate`, `tandem_qwen35_generate_mtp`
- Batching: `batch_prefill_start/chunk`, `batch_prefill_many` (multi-request
  short prompt prefill), `batch_step`, `batch_step_mixed`
- MTP: `mtp_available`, `mtp_prefill_start/chunk`, `mtp_prefill_chunk_mixed`,
  `mtp_step`, `mtp_slot_metrics` (adaptive draft/fallback counters)
- Introspection/profiling helpers and optional workspace/thread binding for
  concurrent iGPU/NPU execution.

## Status and limitations

- Validated on `gfx1151` with Qwen3.5-35B-A3B W8A8 checkpoints: text-only path,
  token-for-token parity against greedy single-request decode for batching and
  MTP validation cases, optional NPU co-execution.
- Not yet covered: vision tower, int4 experts, paged KV cache, multi-node,
  CUDA/NVIDIA backends, and exhaustive OOM/error-path testing.
- The engine is a dedicated single-model backend parallel to the existing H3
  image path; existing H3 kernels and CLI behavior are unchanged.
