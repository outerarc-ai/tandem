// Common helpers for the task-local Tandem Qwen3.5-35B-A3B W8A8 engine (gfx1151).
// All checkpoint tensors are at least 8-byte aligned; global activation buffers
// are allocated 256-byte aligned via hipHostMalloc.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <rocwmma/rocwmma.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>

using u16 = unsigned short;

__device__ __forceinline__ float bf2f(u16 b) { return __uint_as_float((unsigned int)b << 16); }
__device__ __forceinline__ u16 f2bf(float f) {
    const unsigned int u = __float_as_uint(f);
    return (u16)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float round_away(float v) { return v >= 0.0f ? floorf(v + 0.5f) : ceilf(v - 0.5f); }

// 8-byte aligned load of 8 bf16 values (two int2 loads; tensor bases are 8B aligned only).
__device__ __forceinline__ void ld8_bf16_a8(const u16* p, float out[8]) {
    const int2 lo = *reinterpret_cast<const int2*>(p);
    const int2 hi = *reinterpret_cast<const int2*>(p + 4);
    const unsigned int w[4] = {(unsigned int)lo.x, (unsigned int)lo.y, (unsigned int)hi.x, (unsigned int)hi.y};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = bf2f((u16)(w[i] & 0xffffu));
        out[2 * i + 1] = bf2f((u16)(w[i] >> 16));
    }
}
__device__ __forceinline__ void st8_bf16(u16* p, const float in[8]) {
    unsigned int w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = (unsigned int)f2bf(in[2 * i]) | ((unsigned int)f2bf(in[2 * i + 1]) << 16);
    *reinterpret_cast<int4*>(p) = *reinterpret_cast<const int4*>(w);
}
// 8-byte aligned copy of 8 bf16 (2x int2 loads/stores).
__device__ __forceinline__ void cp8_bf16_a8(u16* dst, const u16* src) {
    int2 lo = *reinterpret_cast<const int2*>(src);
    int2 hi = *reinterpret_cast<const int2*>(src + 4);
    int2* d = reinterpret_cast<int2*>(dst);
    d[0] = lo; d[1] = hi;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
__device__ __forceinline__ int warp_reduce_sum_i(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
    v = warp_reduce_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.0f;
    if (threadIdx.x == 0) {
        const int nw = (int)(blockDim.x >> 5);
        for (int i = 0; i < nw; ++i) r += sh[i];
        sh[0] = r;
    }
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float block_reduce_max(float v, float* sh) {
    v = warp_reduce_max(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = -1e30f;
    if (threadIdx.x == 0) {
        const int nw = (int)(blockDim.x >> 5);
        for (int i = 0; i < nw; ++i) r = fmaxf(r, sh[i]);
        sh[0] = r;
    }
    __syncthreads();
    return sh[0];
}
// 8 int8 products accumulated into int32 (scalar unpack; memory-bound GEMV).
__device__ __forceinline__ int dot_i8x8(int2 w, int2 x) {
    const unsigned int ww[2] = {(unsigned int)w.x, (unsigned int)w.y};
    const unsigned int xx[2] = {(unsigned int)x.x, (unsigned int)x.y};
    int acc = 0;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int wv = (int)(signed char)((ww[i] >> (8 * b)) & 0xffu);
            const int xv = (int)(signed char)((xx[i] >> (8 * b)) & 0xffu);
            acc += wv * xv;
        }
    }
    return acc;
}
// 8-byte aligned load of 16 int8 (two 8B-aligned chunks).
__device__ __forceinline__ int4 ld16_i8_a8(const signed char* p) {
    const int2 a = *reinterpret_cast<const int2*>(p);
    const int2 b = *reinterpret_cast<const int2*>(p + 8);
    int4 r; r.x = a.x; r.y = a.y; r.z = b.x; r.w = b.y;
    return r;
}
