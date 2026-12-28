// SPDX-License-Identifier: Apache-2.0
// Modifications Copyright 2026 Tandem contributors (Apache-2.0):
// independent int8 GEMM fused kernel (A/B int8, C int32/raw int32); tiling
// layout inspired by IRON's mm_fused.h / mm_fused_mmul.h (flm.GEMM), with a
// rolled K loop to avoid int8->int32 register spills (no upstream kernel
// source copied verbatim).
#ifndef __MM_FUSED_I8_H__
#define __MM_FUSED_I8_H__

#include "aie_kernels/aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <cstdint>

#if !defined(MM_FUSED_TILE_M) || !defined(MM_FUSED_TILE_K) ||                  \
    !defined(MM_FUSED_TILE_N) || !defined(MM_FUSED_CT_K)
#error "design must pass -DMM_FUSED_TILE_M / _TILE_K / _TILE_N / _CT_K"
#endif
#if !defined(MM_FUSED_OUT_CHUNK) || !defined(MM_FUSED_C_DEPTH)
#error "design must pass -DMM_FUSED_OUT_CHUNK / -DMM_FUSED_C_DEPTH"
#endif

namespace {
constexpr int M = MM_FUSED_TILE_M;
constexpr int MA = MM_FUSED_TILE_MA;
constexpr int K = MM_FUSED_TILE_K;
constexpr int N = MM_FUSED_TILE_N;
constexpr int R = MM_FUSED_R;
constexpr int S = MM_FUSED_S;
constexpr int T = MM_FUSED_T;
constexpr int CT_K = MM_FUSED_CT_K;
constexpr int CHUNK = MM_FUSED_OUT_CHUNK;
constexpr int C_DEPTH = MM_FUSED_C_DEPTH;

static_assert(M % MA == 0, "tile_m must be a whole number of A bands");
static_assert(MA % (2 * R) == 0, "tile_ma must be a multiple of 2*r");
static_assert(N % (2 * T) == 0, "tile_n must be a multiple of 2*t");
static_assert(K % CT_K == 0, "tile_k must be a multiple of the k slice");
static_assert(CT_K % S == 0, "k slice must be a multiple of s");
static_assert(CHUNK % 16 == 0, "out chunk must be a multiple of 16");
static_assert((M * N) % (C_DEPTH * CHUNK) == 0, "C drain must tile exactly");

// 2x2 blocked int8 mmul. Layouts follow flm's mm_fused_mmul_2x2:
//   A: [z][i][r*s] (z=m/r, i=k/s), contiguous per z slice
//   B: [j][i][s*t] (column-major over blocks, block (i,j) at j*colA+i)
//   C: [z][j][r*t] (int32 accumulator)
// K loop is intentionally rolled: unrolling int8->int32 spills 16B/unit K.
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t>
__aie_inline void mm_fused_i8_mmul_2x2(const int8_t *__restrict pA,
                                       const int8_t *__restrict pB,
                                       int32_t *__restrict pC) {
  using MMUL = aie::mmul<r, s, t, int8_t, int8_t, accauto>;
  constexpr unsigned sizeA = r * s;
  constexpr unsigned sizeB = s * t;
  constexpr unsigned sizeC = r * t;

  AIE_LOOP_MAX_ITERATION_COUNT(rowA / 2)
  AIE_LOOP_UNROLL(2)
  for (unsigned z = 0; z < rowA; z += 2) {
    int32_t *__restrict pC1 = pC + (z * colB) * sizeC;
    int32_t *__restrict pC2 = pC + ((z + 1) * colB) * sizeC;
    const int8_t *__restrict pAz = pA + z * colA * sizeA;

    AIE_LOOP_MAX_ITERATION_COUNT(colB / 2)
    for (unsigned j = 0; j < colB; j += 2) {
      const int8_t *__restrict pA1 = pAz;
      const int8_t *__restrict pA2 = pAz + colA * sizeA;
      const int8_t *__restrict pB1 = pB + j * colA * sizeB;
      const int8_t *__restrict pB2 = pB + (j + 1) * colA * sizeB;

      aie::vector<int32_t, sizeC> acc00 = aie::load_v<sizeC>(pC1);
      aie::vector<int32_t, sizeC> acc01 = aie::load_v<sizeC>(pC1 + sizeC);
      aie::vector<int32_t, sizeC> acc10 = aie::load_v<sizeC>(pC2);
      aie::vector<int32_t, sizeC> acc11 = aie::load_v<sizeC>(pC2 + sizeC);
      MMUL C00(acc00), C01(acc01), C10(acc10), C11(acc11);

      AIE_LOOP_MAX_ITERATION_COUNT(colA)
      for (unsigned i = 0; i < colA; ++i) {
        aie::vector<int8_t, sizeA> A0 = aie::load_v<sizeA>(pA1);
        pA1 += sizeA;
        aie::vector<int8_t, sizeA> A1 = aie::load_v<sizeA>(pA2);
        pA2 += sizeA;
        aie::vector<int8_t, sizeB> B0 = aie::load_v<sizeB>(pB1);
        pB1 += sizeB;
        aie::vector<int8_t, sizeB> B1 = aie::load_v<sizeB>(pB2);
        pB2 += sizeB;
        C00.mac(A0, B0);
        C01.mac(A0, B1);
        C10.mac(A1, B0);
        C11.mac(A1, B1);
      }
      aie::store_v(pC1, C00.template to_vector<int32_t>());
      aie::store_v(pC1 + sizeC, C01.template to_vector<int32_t>());
      aie::store_v(pC2, C10.template to_vector<int32_t>());
      aie::store_v(pC2 + sizeC, C11.template to_vector<int32_t>());
      pC1 += 2 * sizeC;
      pC2 += 2 * sizeC;
    }
  }
}
}  // namespace

extern "C" {

void mm_fused_acc_init(int32_t *y_acc) {
  aie::vector<int32_t, 16> z = aie::broadcast<int32_t, 16>(0);
  AIE_LOOP_UNROLL(4)
  for (int i = 0; i < M * N / 16; ++i) {
    aie::store_v(y_acc, z);
    y_acc += 16;
  }
}

// The B chunk carries its N_TILE float32 weight scales right after the int8
// data (see op.pack_b_i8_ws).  Copy them into a persistent per-core L1 buffer
// and replicate each 8-value group twice, so the 16-wide epilogue vector sees
// [w0..w7, w0..w7] matching two adjacent rows of the r x t output layout.
// The scales stay float32: the epilogue multiplies in fp32 and rounds to bf16
// once, matching the iGPU path's single rounding (a bf16 scale multiply added
// a systematic per-channel error that accumulated to latent rel_l2 ~0.2).
void mm_fused_k_step(int8_t *a_buf, int8_t *b_buf, int32_t *y_acc,
                     int32_t band, float *ws_l1) {
#ifndef MM_FUSED_MMUL_OFF
  mm_fused_i8_mmul_2x2<(MA / R), (CT_K / S), (N / T), R, S, T>(
      a_buf, b_buf, y_acc + band * (MA * N));
#endif
  const float *ws_src = reinterpret_cast<const float *>(b_buf + CT_K * N);
  AIE_LOOP_UNROLL(4)
  for (int j = 0; j < N / 8; ++j) {
    aie::vector<float, 8> w8 = aie::load_v<8>(ws_src + j * 8);
    aie::store_v(ws_l1 + j * 16, w8);
    aie::store_v(ws_l1 + j * 16 + 8, w8);
  }
}

#ifdef MM_FUSED_RAW_I32
// Raw int32 accumulator out: the iGPU consumer applies ws*xs in fp32 and
// rounds to bf16 once, matching the iGPU GEMM epilogue bit-for-bit.
void mm_fused_epilogue_chunk(int32_t *y_out, int32_t *y_acc, int32_t outer,
                             int32_t half, int32_t mode,
                             int32_t clamp_min_bits,
                             int32_t clamp_max_bits, float *ws_l1) {
  (void)mode;
  (void)clamp_min_bits;
  (void)clamp_max_bits;
  (void)ws_l1;
  const int32_t *src = y_acc + (outer * C_DEPTH + half) * CHUNK;
  AIE_LOOP_UNROLL(4)
  for (int i = 0; i < CHUNK / 16; ++i) {
    aie::vector<int32_t, 16> v = aie::load_v<16>(src);
    aie::store_v(y_out, v);
    src += 16;
    y_out += 16;
  }
}
#else
// int32 accumulator -> fp32 -> per-output-channel scale in fp32 -> single bf16
// rounding (conv_even). Each chunk is one z slice: [j][r][t] with j=N/T,
// r=R, t=T.
void mm_fused_epilogue_chunk(bfloat16 *y_out, int32_t *y_acc, int32_t outer,
                             int32_t half, int32_t mode,
                             int32_t clamp_min_bits,
                             int32_t clamp_max_bits, float *ws_l1) {
  (void)mode;
  (void)clamp_min_bits;
  (void)clamp_max_bits;
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const int32_t *src = y_acc + (outer * C_DEPTH + half) * CHUNK;
  AIE_LOOP_UNROLL(4)
  for (int j = 0; j < N / T; ++j) {
    aie::vector<float, 16> wv = aie::load_v<16>(ws_l1 + j * 16);
    AIE_LOOP_UNROLL(4)
    for (int rp = 0; rp < R / 2; ++rp) {
      aie::vector<int32_t, 16> iv = aie::load_v<16>(src);
      aie::vector<float, 16> fv = aie::to_float<float>(iv);
      aie::accum<accfloat, 16> out = aie::mul(fv, wv);
      aie::vector<bfloat16, 16> bv = out.template to_vector<bfloat16>();
      aie::store_v(y_out, bv);
      src += 16;
      y_out += 16;
    }
  }
}
#endif

}  // extern "C"

#endif
