# Third-Party Components and Licenses

Original Tandem code in this repository is licensed under MITNC-1.1 (MIT + No Capture; SPDX `LicenseRef-MITNC-1.1`; source-available, not OSI open source; see `LICENSE`). IRON-derived files under `npu/iron_i8/` remain Apache-2.0 (see `LICENSES/Apache-2.0.txt` and their file headers). This repository depends on / derives from the following third-party components. None of the third-party components are vendored in full unless noted; install them separately.

| Component | License | How used / bundled |
|---|---|---|
| **IRON** (AMD/Xilinx) | Apache-2.0 | NPU GEMM dependency. This repository contains **modified copies** of IRON-derived files (`npu/iron_i8/`), not a complete IRON distribution. SPDX/AMD copyright headers are preserved; modification notices are added. Install IRON separately. |
| **ROCm / HIP / rocWMMA** | MIT / AMD license | System installation (`hipcc`, `rocwmma` headers); `engine/csrc/igpu_kernels.hip` includes `<rocwmma/rocwmma.hpp>`. Not bundled. |
| **XRT** (Xilinx Runtime) | Apache-2.0 | Required for NPU bridge (`engine/csrc/npu_bridge.cpp`); not bundled. |
| **Rust crates** | see each crate | `engine/Cargo.lock` pins versions (direct: `fancy-regex 0.11.0`, `unicode-normalization 0.1.25`; transitive include `aho-corasick`, `bit-set`, `bit-vec`, `memchr`, `regex`, `regex-automata`, `regex-syntax`, `tinyvec`); license text is in each crate's package metadata (`cargo metadata`). |
| **MiniMax-H3-Image weights** | MiniMax-H3-Image Community License Agreement | Not included in this repository; see `docs/model.md` and the ModelScope package. |
| **SGLang** | Apache-2.0 | Used only as an external baseline for comparison; not bundled. |
| **Triton** | MIT | Used by legacy concurrency microbenchmarks (`benchmarks/legacy_h3/concurrent_igpu.py`); not bundled. |

## Notes on modified files

- `npu/iron_i8/` files carry `SPDX-License-Identifier: Apache-2.0` and a modification notice (`Modifications Copyright 2026 Tandem contributors (Apache-2.0)`). `design.py` and `op.py` retain AMD copyright notices (derived from IRON); `mm_fused_i8.h`, `fused_mm_i8.py`, and `fused_mm_i8_tile.cc` are independent Tandem-authored int8 implementations whose tiling layout is inspired by IRON's `mm_fused` design; no upstream IRON kernel source is copied verbatim. Modifications include: int8 resident/streaming-B GEMM, packed B with per-channel `ws`, raw int32 accumulator output (`out_i32`, `C_SPLIT=2` half-M drain), configurable `k_tile`/`m_chunk`, `C_DEPTH=2`; the per-channel scales are applied by the iGPU consumer kernels.
- No other IRON files are copied here; the upstream `iron.operators.gemm` is not needed for the int8 NPU build (see `npu/README.md`).
- Check the exact license text in upstream repositories for the versions you install; this file is a summary, not legal advice.

## Model weights and names

MiniMax-H3-Image and related marks belong to MiniMax. AMD, Ryzen, Radeon, Xilinx, and XDNA are trademarks of their respective owners. This project is not affiliated with or endorsed by them.
