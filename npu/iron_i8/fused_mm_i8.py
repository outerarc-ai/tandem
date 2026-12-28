# SPDX-License-Identifier: Apache-2.0
# Modifications Copyright 2026 Tandem contributors (Apache-2.0):
# independent hand-built int8 fused GEMM kernel factory; tiling layout inspired
# by IRON's mm_fused design (no upstream kernel source copied verbatim).
"""Hand-built int8 fused GEMM kernel factory (A/B int8, C int32)."""

import hashlib
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from aie.iron.kernel import ExternalFunction, Kernel
from aie.iron.kernels._common import _include_dirs


class _FusedMMI8Kernel(ExternalFunction):
    mm_fused_acc_init: Kernel
    mm_fused_k_step: Kernel
    mm_fused_epilogue_chunk: Kernel


def fused_mm_i8(
    *,
    dim_m=64,
    dim_k=512,
    dim_n=64,
    band_m=64,
    chunk_k=128,
    out_chunk=512,
    c_depth=2,
    mmul_off=False,
    out_i32=False,
):
    r = s = t = 8
    flags = {
        "TILE_M": dim_m,
        "TILE_MA": band_m,
        "TILE_K": dim_k,
        "TILE_N": dim_n,
        "CT_K": chunk_k,
        "R": r,
        "S": s,
        "T": t,
        "OUT_CHUNK": out_chunk,
        "C_DEPTH": c_depth,
    }
    compile_flags = [f"-DMM_FUSED_{k}={v}" for k, v in flags.items()]
    compile_flags.append("-DMM_FUSED_I8_REV=9")
    # DMA-floor diagnostic: keep the dataflow/fifo/epilogue intact but skip the mmul,
    # so the measured device time is the DMA-only floor.
    if mmul_off:
        compile_flags.append("-DMM_FUSED_MMUL_OFF=1")
    if out_i32:
        compile_flags.append("-DMM_FUSED_RAW_I32=1")
    source = Path(__file__).with_name("fused_mm_i8_tile.cc")
    include_dirs = list(_include_dirs()) + [str(Path(__file__).parent)]
    key = ("fused_mm_i8", str(source), tuple(compile_flags))
    prefix = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
    i8 = np.dtype[np.int8]
    i32 = np.dtype[np.int32]
    bf16 = np.dtype[bfloat16]
    out_ty = i32 if out_i32 else bf16
    fn = _FusedMMI8Kernel(
        "fused_mm_tile",
        source_file=str(source),
        arg_types=[
            np.ndarray[(dim_m * dim_k,), i8],
            np.ndarray[(dim_k * dim_n,), i8],
            np.ndarray[(dim_m * dim_n,), out_ty],
            np.int32,
            np.int32,
            np.int32,
        ],
        include_dirs=include_dirs,
        compile_flags=compile_flags,
        symbol_prefix=prefix,
        contract=None,
    )
    acc = np.ndarray[(dim_m * dim_n,), i32]
    ws_ty = np.ndarray[(2 * dim_n,), np.dtype[np.float32]]
    # Each B chunk carries its N_TILE float32 scales after the int8 data.
    b_chunk = np.ndarray[(chunk_k * dim_n + 4 * dim_n,), i8]
    bind = fn.object_file.bind
    fn.fused_mm_tile = fn
    fn.mm_fused_acc_init = bind("mm_fused_acc_init", [acc])
    fn.mm_fused_k_step = bind(
        "mm_fused_k_step",
        [np.ndarray[(band_m * chunk_k,), i8], b_chunk, acc, np.int32, ws_ty],
    )
    fn.mm_fused_epilogue_chunk = bind(
        "mm_fused_epilogue_chunk",
        [np.ndarray[(out_chunk,), out_ty], acc] + [np.int32] * 5 + [ws_ty],
    )
    return fn
