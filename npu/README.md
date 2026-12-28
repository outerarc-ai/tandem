# NPU (XDNA2 / IRON) components

## Layout

- `iron_i8/` — **modified copies** of IRON-derived GEMM design/op/kernels based on IRON's `flm.GEMM` (Apache-2.0; AMD copyright headers preserved; modification notices added). This is not a complete IRON distribution; install IRON separately. Adds:
  - packed A/B microblocks; B resident in memtile when `k_iters <= B_MAX_SLOTS (8)` and `units <= LOCK_MAX` (qkv/fc1; out/fc2 stream B per k-tile),
  - raw int32 C output (`i8i32`; `ws` is embedded in packed B and applied by the iGPU consumer) with each row-block drained as two half-M objects so the memtile C footprint and resident-B slot budget match the bf16-output design,
  - configurable `k_tile`, `m_chunk`, `C_DEPTH=2`, `ct_k=128`.
- `build_npu_one.py` — build one config/inst stream: `python3 npu/build_npu_one.py M K N k_tile m_chunk [n_tile]`.
- `build_npu_slices.py` — build the H3 N-slice shapes used by the dual-engine path (edit `SLICES` for your model). The shipped list includes M=1280 (1024² dual, seq_len=1088 padded to 1280), M=4352 (2048² dual), and M=512 (dual-check).

## Requirements

- IRON + AIE toolchain (aiecc / mlir-aie) installed in a Python environment.
- `PYTHONPATH` must include `npu/` (for `iron_i8`) and IRON; no IRON files need to be patched (the int8 design is in `npu/iron_i8/`).
- XRT runtime for the engine; device `/dev/accel/accel0`.

## Build

```bash
cd /path/to/tandem
export PYTHONPATH="$PWD/npu:$PYTHONPATH"
python3 npu/build_npu_slices.py
# or:
python3 npu/build_npu_one.py 4352 5376 7168 768 1
```

Output xclbin and `*_M*_K*_N*.bin` instruction streams are written under the `AIEContext` build directory; copy them flat into one directory and set `H3_BUILD` to it so `tandem` can find them (`engine/crates/tandem-model/src/dual.rs` defines the expected prefix/filename pattern).

## Notes

- `C_DEPTH=1` can hang with resident-B and `k_iters>4`; use `C_DEPTH=2`. `C_DEPTH=4`/`CT_K=256` may fail compilation on some toolchains.
- `m_chunk=2` was the historical fallback when the full-K B slice exceeded memtile (512KB); the current default pads K to a `kt=768` multiple with `m_chunk=1` and streams B for out/fc2; see `docs/architecture.md`.
- Build output is tied to the local IRON/toolchain version; do not commit xclbin/insts to git.
