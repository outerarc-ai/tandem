# Build and Run

## Prerequisites

- **Hardware**: AMD Ryzen AI MAX+ 395 (gfx1151 iGPU + XDNA2 NPU). Building the engine requires XRT (the NPU bridge is linked even for iGPU-only runtime); building the NPU xclbin/insts additionally requires IRON and the AIE toolchain. Running iGPU-only does not require an NPU device (`H3_DUAL=0` or `H3_BUILD` unset).
- **OS/driver**: Linux with ROCm 7.x (`hipcc`, rocWMMA headers) and XRT (required to build the engine).
- **Rust**: stable toolchain (edition 2021); tested with `rustc 1.99.0` / `cargo 1.99.0`.
- **Python 3**: for NPU build scripts, pack tooling and evaluation.
- **Container** (recommended): expose `/dev/kfd`, `/dev/dri`, `/dev/accel/accel0` (if NPU), and run with `--ipc=host --ulimit memlock=-1`. See `docker/README.md`.

## 1. Native bridges

```bash
source engine/scripts/env.sh
bash engine/scripts/build_csrc.sh
```

Environment overrides:
- `H3_XRT_DIR` (default `/opt/xilinx/xrt`) — XRT headers/libs.
- `ROCM_DIR` (default `/opt/rocm`).
- `H3_ENGINE` (default repo `engine/`).
- Output: `engine/native/libtandem_igpu_bridge.so`, `engine/native/libtandem_npu_bridge.so` (C ABI symbols: `tandem_igpu_*` for the iGPU kernels, `h3_npu_*` for the NPU bridge).

## 2. Rust engine

```bash
cargo build --release --manifest-path engine/Cargo.toml
# engine/target/release/tandem
```

Cargo dependencies: `fancy-regex =0.11.0`, `unicode-normalization =0.1.25` (pinned; see `engine/Cargo.lock`).
If crates.io is slow, configure a mirror in `~/.cargo/config.toml` (e.g., rsproxy) without changing versions.

## 3. NPU xclbin / instruction streams (optional)

The NPU path requires IRON (AMD/Xilinx) and the AIE toolchain (aiecc / mlir-aie) installed in a separate environment. This repo does **not** vendor IRON.

1. Install IRON (Apache-2.0) in a Python environment with the AIE toolchain.
2. Put `npu/iron_i8/` on `PYTHONPATH` and build the slices (the int8 design lives in `npu/iron_i8/`; upstream `iron.operators.gemm` is not required):

```bash
cd /path/to/repo
export PYTHONPATH="$PWD/npu:$PYTHONPATH"
python3 npu/build_npu_slices.py     # uses H3 slice shapes; see npu/README.md
# or a single shape:
python3 npu/build_npu_one.py 4352 5376 7168 768 1
```

4. Point `H3_BUILD` to the directory containing the generated `*.xclbin` and `*_M*_K*_N*.bin` files:

```bash
export H3_BUILD=/path/to/build
```

If `H3_BUILD` is unset, the engine runs iGPU-only. `H3_DUAL=0` explicitly disables the NPU path.

> Exact xclbin config names/inst filenames are consumed by `engine/crates/tandem-model/src/dual.rs`; inspect `npu/build_npu_slices.py` and `dual.rs` when adapting to a different IRON version.

## 4. Model files

See [docs/model.md](model.md). Summary:

- Download aligned pack from ModelScope (if available), or download Comfy-Org `pruned_int8_convrot` and run `scripts/pack_aligned.py --align 256`.
- Required inputs for `tandem generate`: `--model-dir` (config/tokenizer), `--dit`, `--te`, `--vae`, `--prompt`, `--width`, `--height`, `--seed`, `--out`; `--pdd` is optional (defaults to `<model-dir>/pdd_fused_heads.safetensors`).

## 5. Smoke tests

```bash
cargo test --release --manifest-path engine/Cargo.toml
engine/target/release/tandem gpu-selftest
# with H3_BUILD set:
engine/target/release/tandem dual-check
```

`gpu-selftest` runs kernel-level checks (attention, bf16 linear, VAE, etc.) and returns non-zero on any tolerance violation; approximate attention tests use a looser relative-L2 gate and the remaining microbenchmark diffs are diagnostic. `dual-check` verifies NPU vs iGPU equivalence on all four M=512 projection slices, GPU readback of NPU writes, `xs` rewrite visibility and split kernels, and returns non-zero on any mismatch.

## 6. Run 2K / 6 steps / seed 42

```bash
engine/target/release/tandem generate \
  --model-dir /path/to/config \
  --dit /path/to/dit_aligned.safetensors \
  --te /path/to/te_aligned.safetensors \
  --vae /path/to/minimax_h3_image_vae_fp16.safetensors \
  --pdd /path/to/config/pdd_fused_heads.safetensors \
  --prompt "..." --width 2048 --height 2048 --seed 42 --out out.png
```

Environment switches:
- `H3_DUAL=0`: iGPU-only (default: dual when `H3_BUILD` points to a directory with the matching NPU bucket streams).
- `H3_DUAL_MIN_ROWS` (default 1024): minimum row count for dual; the released buckets are M=1280 (1024²) and M=4352 (2048²), and selection requires an exact padded-M match. Rows below the threshold silently run iGPU-only; a missing bucket/stream or NPU init failure logs the reason. At 1024², `seq_len=1088` maps to M=1280 while `text_len<=256` (e.g., `text_len=257` gives `seq_len=1344`, M=1536, no bucket → iGPU-only).
- `H3_PROFILE=1`: insert per-stage timing/sync; unset or `0` disables (measured ~zero overhead in paired runs; still verify on your machine).
- `H3_BUILD`: NPU xclbin/insts directory (xclbin and `*_M*_K*_N*.bin` must be flat in this directory). If unset/empty the engine runs iGPU-only silently; missing bucket/streams log a reason.
- `H3_LOAD_THREADS` (default 24): threads used to pack/load weights; `H3_VAE_BATCH` (default 9): VAE tile batch size.

Diagnostics / experimental switches (unsupported; kept for reproducing the paper's negative results and debugging):
- `H3_SERIAL=1`: serialize engine launches; `H3_NPU_SYNC=1`: synchronize after NPU calls.
- `H3_DUAL_MASK` (hex, default `0xF`): per-projection NPU enable mask (qkv/out/fc1/fc2); invalid values are rejected (logged, then iGPU-only fallback). `H3_QKV_N`, `H3_FC1_G`, `H3_FC1_U`, `H3_FC2_N`, `H3_OUT_N`: split overrides for calibration (multiples of 128 leaving ≥128 iGPU columns; the corresponding NPU stream must exist; defaults come from the bucket table). An FC1 up-prefix override (`H3_FC1_U>0`) requires the full gate prefix (`H3_FC1_G=14336`).
- `H3_TILES` (default 4), `H3_TILE_PIPE=1` (experimental; with `H3_FC1_G=14336 H3_FC1_U=8448`), `H3_TILE_NPU=0`, `H3_TILE_ATTN=0`, `H3_TILE_DEBUG=1`: attention/FC tiling experiment toggles.
- `H3_ATTN_XBARRIER=N`: diagnostic extra block barriers per attention key tile (default 0; used for the negative result in the paper).
- `H3_DUMP_STEPS_DIR`: dump intermediate step tensors to a directory for quality debugging.

## Troubleshooting

- **`H3_BUILD` unset**: NPU dual is disabled silently (iGPU-only); set `H3_BUILD` to a directory with the xclbin/insts to enable dual.
- **`libtandem_*_bridge.so` missing**: run `build_csrc.sh`; ensure `H3_NATIVE_DIR` or default `engine/native` matches `build.rs`.
- **XRT not found**: set `H3_XRT_DIR`/`XRT_DIR`; verify `/dev/accel/accel0` is passed into the container.
- **memlock errors**: run container with `--ulimit memlock=-1` and `--ipc=host`.
- **Load time jitter after generating a large pack**: page-cache/dirty writeback; use warm runs or wait for writeback; report cold/warm separately.
- **Aligned pack not used**: `scripts/pack_aligned.py --check file.safetensors --align 256`; unaligned tensors trigger the copy fallback.
