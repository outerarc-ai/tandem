// SPDX-License-Identifier: Apache-2.0
// Modifications Copyright 2026 Tandem contributors (Apache-2.0):
// independent int8 GEMM whole-tile wrapper + entry points (see mm_fused_i8.h;
// layout inspired by IRON, no upstream kernel source copied verbatim).
#ifndef MM_FUSED_STEP_MARKERS
#define MM_FUSED_WHOLE_TILE_MARKERS
#endif
#include "mm_fused_i8.h"

constexpr int b_chunk_bytes = MM_FUSED_CT_K * MM_FUSED_TILE_N;

#ifdef MM_FUSED_RAW_I32
#define MM_FUSED_C_TY int32_t
#else
#define MM_FUSED_C_TY bfloat16
#endif

extern "C" void fused_mm_tile(int8_t *a, int8_t *b, MM_FUSED_C_TY *c, int32_t mode,
                              int32_t clamp_min_bits,
                              int32_t clamp_max_bits, float *ws_l1) {
#ifdef MM_FUSED_WHOLE_TILE_MARKERS
  event0();
#endif
  alignas(aie::vector_decl_align)
      int32_t acc[MM_FUSED_TILE_M * MM_FUSED_TILE_N];
  mm_fused_acc_init(acc);
  for (int k = 0; k < MM_FUSED_TILE_K / MM_FUSED_CT_K; ++k)
    for (int band = 0; band < MM_FUSED_TILE_M / MM_FUSED_TILE_MA; ++band)
      mm_fused_k_step(
          a + (k * MM_FUSED_TILE_M + band * MM_FUSED_TILE_MA) * MM_FUSED_CT_K,
          b + k * b_chunk_bytes, acc, band, ws_l1);
  for (int outer = 0; outer < MM_FUSED_TILE_M * MM_FUSED_TILE_N /
                                  (MM_FUSED_C_DEPTH * MM_FUSED_OUT_CHUNK);
       ++outer)
    for (int half = 0; half < MM_FUSED_C_DEPTH; ++half)
      mm_fused_epilogue_chunk(
          c + (outer * MM_FUSED_C_DEPTH + half) * MM_FUSED_OUT_CHUNK, acc,
          outer, half, mode, clamp_min_bits, clamp_max_bits, ws_l1);
#ifdef MM_FUSED_WHOLE_TILE_MARKERS
  event1();
#endif
}
