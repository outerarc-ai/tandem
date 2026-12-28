# Legacy H3 concurrency / NPU microbenchmarks

These scripts were used during development to measure iGPU/NPU co-execution on MiniMax-H3-Image shapes. They are **H3-specific** and depend on Triton (`concurrent_igpu.py`) or IRON/XRT (`concurrent_npu.py`, `npu_int8_gemm_resident.py`). Shapes and split constants reflect the state at the time of the experiment, not the final engine defaults; treat them as examples and adapt before reuse.

- `concurrent_igpu.py`: Triton int8 GEMM side (solo-full / solo-slice / concurrent).
- `concurrent_npu.py`: IRON resident-B NPU side (solo-full / solo-slice / concurrent).
- `npu_int8_gemm_resident.py`: packed/resident-B int8 GEMM microbenchmark (shapes include 2K/4K).

Requires: PyTorch (ROCm build), Triton, IRON, XRT; `npu/` on `PYTHONPATH` (scripts add `../../npu` automatically).
