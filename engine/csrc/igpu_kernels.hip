// gfx1151 iGPU kernels + C ABI (W8A8 ConvRot, attention, DiT/VAE ops); hipHostMalloc buffers shared with NPU.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <rocwmma/rocwmma.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
namespace {
thread_local std::string g_last_error;
void set_error(const std::string& msg) { g_last_error = msg; std::fprintf(stderr, "[h3_igpu] %s\n", msg.c_str()); }
__device__ __forceinline__ float bf16_bits_to_f32(unsigned short b) { return __uint_as_float((unsigned int)b << 16); }
// RNE f32->bf16 (branchless; Inf preserved, NaN payload not canonicalized).
__device__ __forceinline__ unsigned short f32_to_bf16_bits(float f) {
    const unsigned int u = __float_as_uint(f);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
__device__ __forceinline__ float round_away(float v) { return v >= 0.0f ? floorf(v + 0.5f) : ceilf(v - 0.5f); }
// NPU slice dequant: raw int32 acc -> f32 -> * xs -> * ws -> bf16 RNE,
// identical to the iGPU int8 GEMM epilogue's single rounding.
__device__ __forceinline__ float npu_dequant(int acc, float xs_row, float ws_col) {
    return bf16_bits_to_f32(f32_to_bf16_bits((float)acc * xs_row * ws_col)); }
__device__ __forceinline__ void ld8_bf16(const unsigned short* p, float out[8]) {
    const int4 v = *reinterpret_cast<const int4*>(p);
    const unsigned int w[4] = {(unsigned int)v.x, (unsigned int)v.y, (unsigned int)v.z, (unsigned int)v.w};
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
        out[2 * i] = bf16_bits_to_f32((unsigned short)(w[i] & 0xffffu));
        out[2 * i + 1] = bf16_bits_to_f32((unsigned short)(w[i] >> 16)); }
}
__device__ __forceinline__ void st8_bf16(unsigned short* p, const float in[8]) {
    unsigned int w[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) w[i] = (unsigned int)f32_to_bf16_bits(in[2 * i]) | ((unsigned int)f32_to_bf16_bits(in[2 * i + 1]) << 16);
    *reinterpret_cast<int4*>(p) = *reinterpret_cast<const int4*>(w);
}
__device__ __forceinline__ void h4_apply(float x0, float x1, float x2, float x3, int r, float& out) {
    const float a = (r == 3) ? -x0 : x0, b = (r == 2) ? -x1 : x1;
    const float c = (r == 1) ? -x2 : x2, d = (r == 0) ? -x3 : x3;
    out = ((a + b) + c) + d; }
__device__ __forceinline__ float act_scale(float all) {
    return fminf(fmaxf(all, 1e-6f) * (1.0f / 127.0f), 1.0e36f); }
__device__ __forceinline__ float h256_rotate(int tid, int lane, float v, float* b0, float* b1) {
    b0[tid] = v;
    __syncthreads();
    _Pragma("unroll") for (int pass = 0; pass < 2; ++pass) {
        float* src = pass ? b1 : b0;
        float* dst = pass ? b0 : b1;
        const int s = pass ? 16 : 64, r = (tid / s) & 3, j = tid & (s - 1), base = (tid / (4 * s)) * (4 * s);
        float out;
        h4_apply(src[base + j], src[base + j + s], src[base + j + 2 * s], src[base + j + 3 * s], r, out);
        dst[tid] = out;
        __syncthreads(); }
    v = b0[tid];
    { const int r = (lane >> 2) & 3, j = lane & 3, bl = lane & ~15;
        const float v0 = __shfl_sync(0xffffffffull, v, bl + j), v1 = __shfl_sync(0xffffffffull, v, bl + j + 4);
        const float v2 = __shfl_sync(0xffffffffull, v, bl + j + 8), v3 = __shfl_sync(0xffffffffull, v, bl + j + 12);
        h4_apply(v0, v1, v2, v3, r, v); }
    { const int r = lane & 3, bl = lane & ~3;
        const float v0 = __shfl_sync(0xffffffffull, v, bl), v1 = __shfl_sync(0xffffffffull, v, bl + 1);
        const float v2 = __shfl_sync(0xffffffffull, v, bl + 2), v3 = __shfl_sync(0xffffffffull, v, bl + 3);
        h4_apply(v0, v1, v2, v3, r, v); }
    return v * (1.0f / 16.0f); }
// Two independent 256-point Hadamard rotations batched under one barrier
// sequence (3 __syncthreads per 2 rows of groups instead of 3 per group).
// Bit-exact with two sequential h256_rotate calls.
__device__ __forceinline__ void h256_rotate2(int tid, int lane, float va, float vb,
                                             float* a0, float* a1, float* b0, float* b1,
                                             float& ra, float& rb) {
    a0[tid] = va; b0[tid] = vb;
    __syncthreads();
    { const int r = (tid >> 6) & 3, j = tid & 63;
      float oa, ob;
      h4_apply(a0[j], a0[j + 64], a0[j + 128], a0[j + 192], r, oa); a1[tid] = oa;
      h4_apply(b0[j], b0[j + 64], b0[j + 128], b0[j + 192], r, ob); b1[tid] = ob; }
    __syncthreads();
    { const int r = (tid >> 4) & 3, j = tid & 15, base = (tid >> 6) << 6;
      float oa, ob;
      h4_apply(a1[base + j], a1[base + j + 16], a1[base + j + 32], a1[base + j + 48], r, oa); a0[tid] = oa;
      h4_apply(b1[base + j], b1[base + j + 16], b1[base + j + 32], b1[base + j + 48], r, ob); b0[tid] = ob; }
    __syncthreads();
    float xa = a0[tid], xb = b0[tid];
    { const int r = (lane >> 2) & 3, j = lane & 3, bl = lane & ~15;
        const float a_0 = __shfl_sync(0xffffffffull, xa, bl + j), a_1 = __shfl_sync(0xffffffffull, xa, bl + j + 4);
        const float a_2 = __shfl_sync(0xffffffffull, xa, bl + j + 8), a_3 = __shfl_sync(0xffffffffull, xa, bl + j + 12);
        h4_apply(a_0, a_1, a_2, a_3, r, xa);
        const float b_0 = __shfl_sync(0xffffffffull, xb, bl + j), b_1 = __shfl_sync(0xffffffffull, xb, bl + j + 4);
        const float b_2 = __shfl_sync(0xffffffffull, xb, bl + j + 8), b_3 = __shfl_sync(0xffffffffull, xb, bl + j + 12);
        h4_apply(b_0, b_1, b_2, b_3, r, xb); }
    { const int r = lane & 3, bl = lane & ~3;
        const float a_0 = __shfl_sync(0xffffffffull, xa, bl), a_1 = __shfl_sync(0xffffffffull, xa, bl + 1);
        const float a_2 = __shfl_sync(0xffffffffull, xa, bl + 2), a_3 = __shfl_sync(0xffffffffull, xa, bl + 3);
        h4_apply(a_0, a_1, a_2, a_3, r, xa);
        const float b_0 = __shfl_sync(0xffffffffull, xb, bl), b_1 = __shfl_sync(0xffffffffull, xb, bl + 1);
        const float b_2 = __shfl_sync(0xffffffffull, xb, bl + 2), b_3 = __shfl_sync(0xffffffffull, xb, bl + 3);
        h4_apply(b_0, b_1, b_2, b_3, r, xb); }
    ra = xa * (1.0f / 16.0f);
    rb = xb * (1.0f / 16.0f); }
// 64-thread-per-group form of the same 256-point rotation:
// thread u owns the four consecutive elements 4u..4u+3, so D(bits 0,1) is
// in-thread, C(bits 2,3) and B(bits 4,5) are warp shuffles, and A(bits 6,7)
// goes through `sh` (256 f32). Same radix-4 graph and h4_apply operand order
// as h256_rotate -> bit-exact. Contains one __syncthreads(); the caller must
// add another before `sh` is overwritten (see silu_mul_rotq_kernel).
__device__ __forceinline__ void h256_rot4col(int u, float v[4], float* sh) {
    sh[u * 4 + 0] = v[0]; sh[u * 4 + 1] = v[1]; sh[u * 4 + 2] = v[2]; sh[u * 4 + 3] = v[3];
    __syncthreads();
    float a[4];
    { const int rA = (u >> 4) & 3, base = u & 15;
      _Pragma("unroll") for (int r = 0; r < 4; ++r)
          h4_apply(sh[(base + 0) * 4 + r], sh[(base + 16) * 4 + r], sh[(base + 32) * 4 + r],
                   sh[(base + 48) * 4 + r], rA, a[r]); }
    float b[4];
    { const int rB = (u >> 2) & 3, j = (u & 3) + 16 * ((u >> 4) & 3);
      _Pragma("unroll") for (int r = 0; r < 4; ++r) {
          const float x0 = __shfl_sync(0xffffffffull, a[r], (j + 0) & 31);
          const float x1 = __shfl_sync(0xffffffffull, a[r], (j + 4) & 31);
          const float x2 = __shfl_sync(0xffffffffull, a[r], (j + 8) & 31);
          const float x3 = __shfl_sync(0xffffffffull, a[r], (j + 12) & 31);
          h4_apply(x0, x1, x2, x3, rB, b[r]); } }
    float c[4];
    { const int rC = u & 3, base = u & ~3;
      _Pragma("unroll") for (int r = 0; r < 4; ++r) {
          const float x0 = __shfl_sync(0xffffffffull, b[r], (base + 0) & 31);
          const float x1 = __shfl_sync(0xffffffffull, b[r], (base + 1) & 31);
          const float x2 = __shfl_sync(0xffffffffull, b[r], (base + 2) & 31);
          const float x3 = __shfl_sync(0xffffffffull, b[r], (base + 3) & 31);
          h4_apply(x0, x1, x2, x3, rC, c[r]); } }
    _Pragma("unroll") for (int r = 0; r < 4; ++r) {
        float o;
        h4_apply(c[0], c[1], c[2], c[3], r, o);
        v[r] = o * (1.0f / 16.0f); } }
__device__ __forceinline__ float row_act_scale(float local_max, float* warp_max, float* out_scale, int tid, int lane) {
    float m = local_max;
    _Pragma("unroll") for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    if (lane == 0) warp_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        float all = warp_max[0];
    _Pragma("unroll") for (int i = 1; i < 8; ++i) all = fmaxf(all, warp_max[i]);
        *out_scale = act_scale(all); }
    __syncthreads();
    return *out_scale; }
template <int NG>
__device__ __forceinline__ void rotq_store(const float* rot, float scale, int tid, signed char* qrow) {
    const float inv = 1.0f / scale;
    _Pragma("unroll") for (int g = 0; g < NG; ++g) {
        float q = round_away(rot[g] * inv);
        qrow[(g << 8) + tid] = (signed char)fminf(fmaxf(q, -127.0f), 127.0f); } }
template <int NG>
__global__ void rotate_quantize_t_kernel(const unsigned short* __restrict__ x, signed char* __restrict__ qx,
                                         float* __restrict__ xs, int M, int K, long long q_ld) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31;
    __shared__ float b0[256], b1[256], c0[256], c1[256], warp_max[8], row_scale;
    float rot[NG];
    const unsigned short* xrow = x + (long long)row * K;
    float local_max = 0.0f;
    constexpr int NPAIR = NG / 2;
    _Pragma("unroll") for (int p = 0; p < NPAIR; ++p) {
        const float va = bf16_bits_to_f32(xrow[((2 * p) << 8) + tid]);
        const float vb = bf16_bits_to_f32(xrow[(((2 * p) + 1) << 8) + tid]);
        float oa, ob;
        h256_rotate2(tid, lane, va, vb, b0, b1, c0, c1, oa, ob);
        rot[2 * p] = oa; rot[2 * p + 1] = ob;
        local_max = fmaxf(local_max, fmaxf(fabsf(oa), fabsf(ob))); }
    if constexpr (NG & 1) {
        const float v = h256_rotate(tid, lane, bf16_bits_to_f32(xrow[((NG - 1) << 8) + tid]), b0, b1);
        rot[NG - 1] = v;
        local_max = fmaxf(local_max, fabsf(v)); }
    const float scale = row_act_scale(local_max, warp_max, &row_scale, tid, lane);
    if (tid == 0) xs[row] = scale;
    rotq_store<NG>(rot, scale, tid, qx + (long long)row * q_ld);
}
__global__ void rotate_quantize_kernel(const unsigned short* __restrict__ x, signed char* __restrict__ qx,
                                       float* __restrict__ xs, int M, int K, long long q_ld) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, ng = K >> 8;
    __shared__ float b0[256], b1[256], warp_max[8], row_scale;
    const unsigned short* xrow = x + (long long)row * K;
    signed char* qrow = qx + (long long)row * q_ld;
    float local_max = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const float v = h256_rotate(tid, lane, bf16_bits_to_f32(xrow[(g << 8) + tid]), b0, b1);
        local_max = fmaxf(local_max, fabsf(v)); }
    const float scale = row_act_scale(local_max, warp_max, &row_scale, tid, lane);
    if (tid == 0) xs[row] = scale;
    const float inv = 1.0f / scale;
    for (int g = 0; g < ng; ++g) {
        const float v = h256_rotate(tid, lane, bf16_bits_to_f32(xrow[(g << 8) + tid]), b0, b1) * inv;
        qrow[(g << 8) + tid] = (signed char)fminf(fmaxf(round_away(v), -127.0f), 127.0f); } }
using FragA = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, int8_t, rocwmma::row_major>;
using FragB = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, int8_t, rocwmma::col_major>;
using FragAcc = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, int32_t>;
template <typename FragT>
__device__ __forceinline__ void fill_frag_i8(FragT& f, const int2& raw) {
    auto& st = *f;
    st[0] = raw.x;
    st[1] = raw.y; }
__device__ __forceinline__ void store_lds_i8(signed char* dst, const int4& v) {
    int2* p = reinterpret_cast<int2*>(dst);
    p[0] = make_int2(v.x, v.y);
    p[1] = make_int2(v.z, v.w); }
constexpr int BM = 128, BN = 256, BK = 128, PAD = 8, LD_S = BK + PAD;
constexpr int WARPS_M = 4, WARPS_N = 4, WARPS = WARPS_M * WARPS_N, THREADS = WARPS * 32;
constexpr int SEGS = BK / 16, LOAD_ITERS = (BM + BN) * SEGS / THREADS;
constexpr int WARP_M_FRAGS = BM / (WARPS_M * 16), WARP_N_FRAGS = BN / (WARPS_N * 16);
__global__ void __launch_bounds__(THREADS)
int8_linear_kernel(const signed char* __restrict__ A, const signed char* __restrict__ W,
                   const float* __restrict__ xs, const float* __restrict__ ws,
                   unsigned short* __restrict__ out, int M, int N, int K, long long out_ld, long long a_ld,
                   unsigned short* __restrict__ vt, int v_start, int vt_tiles) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
    constexpr int G = 4;
    const int m_blocks = (M + BM - 1) / BM, n_blocks = (N + BN - 1) / BN;
    const int bid = blockIdx.y * gridDim.x + blockIdx.x;
    const int per_group = G * n_blocks, gid = bid / per_group, first_m = gid * G;
    int gm = m_blocks - first_m;
    if (gm > G) gm = G;
    const int within = bid - gid * per_group;
    const int n0 = (within / gm) * BN, m0 = (first_m + (within % gm)) * BM;
    __shared__ __align__(16) signed char sAB[(BM + BN) * LD_S];
    signed char* sA = sAB;
    signed char* sB = sAB + BM * LD_S;
    FragAcc acc[WARP_M_FRAGS][WARP_N_FRAGS];
    _Pragma("unroll") for (int i = 0; i < WARP_M_FRAGS; ++i)
    _Pragma("unroll") for (int j = 0; j < WARP_N_FRAGS; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    const int nk = K / BK;
    const signed char* a_base = A + (long long)m0 * a_ld;
    const signed char* w_base = W + (long long)n0 * K;
    int a_rows = M - m0, b_rows = N - n0;
    if (a_rows > BM) a_rows = BM;
    if (a_rows < 0) a_rows = 0;
    if (b_rows > BN) b_rows = BN;
    if (b_rows < 0) b_rows = 0;
    const int lds_seg = tid % SEGS, lds_row0 = tid / SEGS;
    int4 ra[LOAD_ITERS], rb[LOAD_ITERS];
    auto load_tile = [&](int kt) {
        const int k0 = kt * BK + lds_seg * 16;
    _Pragma("unroll") for (int it = 0; it < LOAD_ITERS; ++it) {
            const int r = lds_row0 + it * (THREADS / SEGS);
            ra[it] = (r < a_rows) ? *reinterpret_cast<const int4*>(a_base + (long long)r * a_ld + k0) : make_int4(0, 0, 0, 0);
            rb[it] = (r >= BM && r - BM < b_rows) ? *reinterpret_cast<const int4*>(w_base + (long long)(r - BM) * K + k0) : make_int4(0, 0, 0, 0); }
    };
    auto store_tile = [&]() {
    _Pragma("unroll") for (int it = 0; it < LOAD_ITERS; ++it) {
            const int r = lds_row0 + it * (THREADS / SEGS);
            if (r < BM) store_lds_i8(&sA[r * LD_S + lds_seg * 16], ra[it]);
            else store_lds_i8(&sB[(r - BM) * LD_S + lds_seg * 16], rb[it]); }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < SEGS; ++ks) {
            FragA fa[WARP_M_FRAGS];
            FragB fb[WARP_N_FRAGS];
    _Pragma("unroll") for (int i = 0; i < WARP_M_FRAGS; ++i) {
                const int row = warp_m * (16 * WARP_M_FRAGS) + i * 16 + (lane & 15);
                fill_frag_i8(fa[i], *reinterpret_cast<const int2*>(sA + row * LD_S + ks * 16 + (lane >> 4) * 8)); }
    _Pragma("unroll") for (int j = 0; j < WARP_N_FRAGS; ++j) {
                const int row = warp_n * (16 * WARP_N_FRAGS) + j * 16 + (lane & 15);
                fill_frag_i8(fb[j], *reinterpret_cast<const int2*>(sB + row * LD_S + ks * 16 + (lane >> 4) * 8)); }
    _Pragma("unroll") for (int i = 0; i < WARP_M_FRAGS; ++i)
    _Pragma("unroll") for (int j = 0; j < WARP_N_FRAGS; ++j) rocwmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]); }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); } }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    _Pragma("unroll") for (int i = 0; i < WARP_M_FRAGS; ++i) {
        const int frag_m = m0 + warp_m * (16 * WARP_M_FRAGS) + i * 16;
    _Pragma("unroll") for (int j = 0; j < WARP_N_FRAGS; ++j) {
            const int frag_n = n0 + warp_n * (16 * WARP_N_FRAGS) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8, gm = frag_m + r, gn = frag_n + c;
            if (gm < M && gn + 7 < N) {
                const float x = xs[gm];
                float vals[8];
    _Pragma("unroll") for (int e = 0; e < 8; ++e) vals[e] = (float)scratch[r * 16 + c + e] * x * ws[gn + e];
                unsigned short packed[8];
    _Pragma("unroll") for (int e = 0; e < 8; ++e) packed[e] = f32_to_bf16_bits(vals[e]);
                if (vt != nullptr && gn >= v_start) {
                    // V columns go straight to the blocked V^T layout
                    // vt[head][key_tile][dim][key] used by attention.
                    const int rel = gn - v_start, head = rel >> 7, dim0 = rel & 127;
                    unsigned short* dst = vt + (((long long)head * vt_tiles + (gm >> 5)) << 12) + (dim0 << 5) + (gm & 31);
    _Pragma("unroll") for (int e = 0; e < 8; ++e) dst[e * 32] = packed[e];
                } else {
                    *reinterpret_cast<int4*>(out + (long long)gm * out_ld + gn) = *reinterpret_cast<const int4*>(packed); }
            } else if (gm < M) {
                for (int e = 0; e < 8; ++e) {
                    const int n = gn + e;
                    if (n < N) out[(long long)gm * out_ld + n] = f32_to_bf16_bits((float)scratch[r * 16 + c + e] * xs[gm] * ws[n]); } }
            __syncwarp(); } } }
__device__ __forceinline__ float block_reduce_sum(float v, float* shared_red) {
    _Pragma("unroll") for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (lane == 0) shared_red[wave] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float all = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) all += shared_red[i];
        shared_red[0] = all; }
    __syncthreads();
    return shared_red[0]; }
__device__ __forceinline__ float warp_reduce_sum(float v) {
    _Pragma("unroll") for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v; }
template <int NG>
__global__ void modulate_rotq_kernel(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                                     const float* __restrict__ shift, const float* __restrict__ scale,
                                     const int* __restrict__ idx, signed char* __restrict__ qx,
                                     float* __restrict__ xs, int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, lane = tid & 31;
    __shared__ float b0[256], b1[256], warp_max[8], red[32], row_scale;
    const unsigned short* xrow = x + (long long)row * K;
    const int m = idx[row];
    const float *sh = shift + (long long)m * K, *sc = scale + (long long)m * K;
    float xv[NG], ss = 0.0f;
    _Pragma("unroll") for (int g = 0; g < NG; ++g) {
        const float v = bf16_bits_to_f32(xrow[(g << 8) + tid]);
        xv[g] = v;
        ss += v * v; }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, red) / (float)K + eps);
    float rot[NG], local_max = 0.0f;
    _Pragma("unroll") for (int g = 0; g < NG; ++g) {
        const int c = (g << 8) + tid;
        const unsigned short hb = f32_to_bf16_bits(xv[g] * inv_rms * bf16_bits_to_f32(w[c]));
        const float ov = bf16_bits_to_f32(hb) * (1.0f + sc[c]) + sh[c];
        const float v = h256_rotate(tid, lane, bf16_bits_to_f32(f32_to_bf16_bits(ov)), b0, b1);
        rot[g] = v;
        local_max = fmaxf(local_max, fabsf(v)); }
    const float s = row_act_scale(local_max, warp_max, &row_scale, tid, lane);
    if (tid == 0) xs[row] = s;
    rotq_store<NG>(rot, s, tid, qx + (long long)row * K);
}
// Fused gate residual + modulate RMSNorm + Hadamard rotate + int8 quantize:
// x_out = bf16(x_prev + gate * other_scaled); qx/xs = rotate_quantize(norm(x_out)).
template <int NG>
__global__ void gate_modulate_rotq_kernel(
    const unsigned short* __restrict__ x_prev, const float* __restrict__ gate,
    const unsigned short* __restrict__ other_a, const float* __restrict__ xs_in,
    const int* __restrict__ other_b, const float* __restrict__ ws, const int* __restrict__ idx,
    const unsigned short* __restrict__ w, const float* __restrict__ shift, const float* __restrict__ scale,
    unsigned short* __restrict__ x_out, signed char* __restrict__ qx, float* __restrict__ xs_out,
    int rows, int K, float eps, int split) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, lane = tid & 31;
    __shared__ float b0[256], b1[256], c0[256], c1[256], warp_max[8], red[32], row_scale;
    const int m = idx[row];
    const float *sh = shift + (long long)m * K, *sc = scale + (long long)m * K;
    const unsigned short* xr = x_prev + (long long)row * K;
    const unsigned short* oa = other_a + (long long)row * K;
    const int* ob = split > 0 ? other_b + (long long)row * split : nullptr;
    const float* g = gate + (long long)m * K;
    const float xscale = split > 0 ? xs_in[row] : 1.0f;
    unsigned short* orow = x_out + (long long)row * K;
    float xv[NG], ss = 0.0f;
    _Pragma("unroll") for (int grp = 0; grp < NG; ++grp) {
        const int c = (grp << 8) + tid;
        const bool b = c < split;
        const float ov = b ? npu_dequant(ob[c], xscale, ws[c]) : bf16_bits_to_f32(oa[c]);
        const unsigned short vb = f32_to_bf16_bits(bf16_bits_to_f32(xr[c]) + g[c] * ov);
        orow[c] = vb;
        const float xf = bf16_bits_to_f32(vb);
        xv[grp] = xf;
        ss += xf * xf; }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, red) / (float)K + eps);
    float rot[NG], local_max = 0.0f;
    constexpr int NPAIR = NG / 2;
    _Pragma("unroll") for (int p = 0; p < NPAIR; ++p) {
        const int ga = 2 * p, gb = 2 * p + 1;
        const int ca = (ga << 8) + tid, cb = (gb << 8) + tid;
        const unsigned short hba = f32_to_bf16_bits(xv[ga] * inv_rms * bf16_bits_to_f32(w[ca]));
        const float ova = bf16_bits_to_f32(hba) * (1.0f + sc[ca]) + sh[ca];
        const unsigned short hbb = f32_to_bf16_bits(xv[gb] * inv_rms * bf16_bits_to_f32(w[cb]));
        const float ovb = bf16_bits_to_f32(hbb) * (1.0f + sc[cb]) + sh[cb];
        float oa, ob;
        h256_rotate2(tid, lane, bf16_bits_to_f32(f32_to_bf16_bits(ova)), bf16_bits_to_f32(f32_to_bf16_bits(ovb)), b0, b1, c0, c1, oa, ob);
        rot[ga] = oa; rot[gb] = ob;
        local_max = fmaxf(local_max, fmaxf(fabsf(oa), fabsf(ob))); }
    if constexpr (NG & 1) {
        const int c = ((NG - 1) << 8) + tid;
        const unsigned short hb = f32_to_bf16_bits(xv[NG - 1] * inv_rms * bf16_bits_to_f32(w[c]));
        const float ov = bf16_bits_to_f32(hb) * (1.0f + sc[c]) + sh[c];
        const float v = h256_rotate(tid, lane, bf16_bits_to_f32(f32_to_bf16_bits(ov)), b0, b1);
        rot[NG - 1] = v;
        local_max = fmaxf(local_max, fabsf(v)); }
    const float s = row_act_scale(local_max, warp_max, &row_scale, tid, lane);
    if (tid == 0) xs_out[row] = s;
    rotq_store<NG>(rot, s, tid, qx + (long long)row * K);
}
__global__ void modulate_rmsnorm_kernel(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                                        const float* __restrict__ shift, const float* __restrict__ scale,
                                        const int* __restrict__ idx, unsigned short* __restrict__ out,
                                        int rows, int cols, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int t = threadIdx.x, nthreads = blockDim.x;
    __shared__ float red[32];
    const unsigned short* xr = x + (long long)r * cols;
    float ss = 0.0f;
    for (int c = t; c < cols; c += nthreads) { const float v = bf16_bits_to_f32(xr[c]); ss += v * v; }
    const float inv = rsqrtf(block_reduce_sum(ss, red) / (float)cols + eps);
    const int m = idx[r];
    const float *sh = shift + (long long)m * cols, *sc = scale + (long long)m * cols;
    unsigned short* orow = out + (long long)r * cols;
    for (int c = t; c < cols; c += nthreads) {
        const float v = bf16_bits_to_f32(xr[c]);
        const unsigned short h = f32_to_bf16_bits(v * inv * bf16_bits_to_f32(w[c]));
        orow[c] = f32_to_bf16_bits(bf16_bits_to_f32(h) * (1.0f + sc[c]) + sh[c]); } }
__global__ void rmsnorm_kernel(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                               unsigned short* __restrict__ out, int rows, int cols, float eps, int has_w) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int t = threadIdx.x, nthreads = blockDim.x;
    __shared__ float red[32];
    const unsigned short* xr = x + (long long)r * cols;
    float ss = 0.0f;
    for (int c = t; c < cols; c += nthreads) { const float v = bf16_bits_to_f32(xr[c]); ss += v * v; }
    const float inv = rsqrtf(block_reduce_sum(ss, red) / (float)cols + eps);
    unsigned short* orow = out + (long long)r * cols;
    for (int c = t; c < cols; c += nthreads) {
        const float v = bf16_bits_to_f32(xr[c]);
        orow[c] = f32_to_bf16_bits(has_w ? v * inv * bf16_bits_to_f32(w[c]) : v * inv); } }
__global__ void gate_residual_kernel(const unsigned short* __restrict__ x, const float* __restrict__ gate,
                                     const unsigned short* __restrict__ other_a, const float* __restrict__ xs,
                                     const int* __restrict__ other_b, const float* __restrict__ ws,
                                     const int* __restrict__ idx, unsigned short* __restrict__ out,
                                     int rows, int cols, int split) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int t = threadIdx.x, nthreads = blockDim.x, m = idx[r];
    const float* g = gate + (long long)m * cols;
    const unsigned short* xr = x + (long long)r * cols;
    const unsigned short* oa = other_a + (long long)r * cols;
    const int* ob = split > 0 ? other_b + (long long)r * split : nullptr;
    const float scale = split > 0 ? xs[r] : 1.0f;
    unsigned short* orow = out + (long long)r * cols;
    for (int c0 = t * 8; c0 < cols; c0 += nthreads * 8) {
        const bool b = c0 < split;
        float xv[8], ov[8], res[8];
        ld8_bf16(xr + c0, xv);
        if (b) {
            _Pragma("unroll") for (int e = 0; e < 8; ++e) ov[e] = npu_dequant(ob[c0 + e], scale, ws[c0 + e]);
        } else {
            ld8_bf16(oa + c0, ov); }
        const float4 ga = *reinterpret_cast<const float4*>(g + c0), gb = *reinterpret_cast<const float4*>(g + c0 + 4);
        const float gv[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
        _Pragma("unroll") for (int e = 0; e < 8; ++e) res[e] = xv[e] + gv[e] * ov[e];
        st8_bf16(orow + c0, res); }
}
__global__ void silu_mul_kernel(const unsigned short* __restrict__ hidden_a, const int* __restrict__ hidden_b,
                                const float* __restrict__ xs, const float* __restrict__ ws,
                                unsigned short* __restrict__ out, int rows, int half,
                                long long ld_a, long long ld_b, int split) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int t = threadIdx.x, nthreads = blockDim.x;
    const unsigned short* arow = hidden_a + (long long)r * ld_a;
    const int* brow = split > 0 ? hidden_b + (long long)r * ld_b : nullptr;
    const float scale = xs ? xs[r] : 1.0f;
    unsigned short* orow = out + (long long)r * half;
    for (int c0 = t * 8; c0 < half; c0 += nthreads * 8) {
        float g[8], u[8], o[8];
        auto load8 = [&](int c, float dst[8]) {
            if (c < split) {
                _Pragma("unroll") for (int e = 0; e < 8; ++e) dst[e] = npu_dequant(brow[c + e], scale, ws[c + e]);
            } else {
                ld8_bf16(arow + c, dst); }
        };
        load8(c0, g);
        load8(half + c0, u);
        _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            const float sig = 1.0f / (1.0f + expf(-g[e]));
            const float sv = bf16_bits_to_f32(f32_to_bf16_bits(g[e] * sig));
            o[e] = sv * u[e]; }
        st8_bf16(orow + c0, o); }
}
// Fused SwiGLU (gate/up, NPU-split aware) + Hadamard rotate + int8 quantize.
// 4 concurrent groups per 256-thread block, 64 threads per group: thread u
// owns the four consecutive columns 4u..4u+3, so each round loads two 4-wide
// bf16 vectors and stores one packed 4-byte int8 vector (128B per warp store
// instead of 32B), and the rotation runs through h256_rot4col.
template <int NG>
__global__ void __launch_bounds__(256, 3)
silu_mul_rotq_kernel(const unsigned short* __restrict__ hidden_a, const int* __restrict__ hidden_b,
                                     const int* __restrict__ hidden_c,
                                     const float* __restrict__ xs_in, const float* __restrict__ ws,
                                     signed char* __restrict__ qx,
                                     float* __restrict__ xs_out, int rows, int half, long long ld_a, long long ld_b,
                                     long long ld_c, int split, int split_c,
                                     long long q_ld) {
    static_assert(NG % 4 == 0, "silu_mul_rotq_kernel: NG must be a multiple of 4");
    constexpr int NRND = NG / 4;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, lane = tid & 31;
    const int set = tid >> 6, u = tid & 63;
    __shared__ float sh[4][256], warp_max[8], row_scale;
    const unsigned short* arow = hidden_a + (long long)row * ld_a;
    const int* brow = split > 0 ? hidden_b + (long long)row * ld_b : nullptr;
    const int* crow = split_c > 0 ? hidden_c + (long long)row * ld_c : nullptr;
    const float scale = xs_in ? xs_in[row] : 1.0f;
    const bool va = ((unsigned long long)(const void*)arow & 7ull) == 0;
    const bool vb = ((unsigned long long)(const void*)brow & 15ull) == 0;
    const bool vc = ((unsigned long long)(const void*)crow & 15ull) == 0;
    auto load4 = [](const unsigned short* p, float dst[4]) {
        const int2 v = *reinterpret_cast<const int2*>(p);
        const unsigned int w0 = (unsigned int)v.x, w1 = (unsigned int)v.y;
        dst[0] = bf16_bits_to_f32((unsigned short)(w0 & 0xffffu));
        dst[1] = bf16_bits_to_f32((unsigned short)(w0 >> 16));
        dst[2] = bf16_bits_to_f32((unsigned short)(w1 & 0xffffu));
        dst[3] = bf16_bits_to_f32((unsigned short)(w1 >> 16)); };
    float rot[NG], local_max = 0.0f;
    _Pragma("unroll") for (int rnd = 0; rnd < NRND; ++rnd) {
        const int g = rnd * 4 + set;
        const int base = (g << 8) + 4 * u;
        float gv[4];
        if (base + 3 < split && vb) {
            const int4 v = *reinterpret_cast<const int4*>(brow + base);
            const int a4[4] = {v.x, v.y, v.z, v.w};
            _Pragma("unroll") for (int r = 0; r < 4; ++r) gv[r] = npu_dequant(a4[r], scale, ws[base + r]);
        } else if (base >= split && va) {
            load4(arow + base, gv);
        } else {
            _Pragma("unroll") for (int r = 0; r < 4; ++r) {
                const int col = base + r;
                gv[r] = (col < split) ? npu_dequant(brow[col], scale, ws[col]) : bf16_bits_to_f32(arow[col]); } }
        float uv[4];
        if (base + 3 < split_c && vc) {
            const int4 v = *reinterpret_cast<const int4*>(crow + base);
            const int a4[4] = {v.x, v.y, v.z, v.w};
            _Pragma("unroll") for (int r = 0; r < 4; ++r) uv[r] = npu_dequant(a4[r], scale, ws[half + base + r]);
        } else if (base >= split_c && va) {
            load4(arow + half + base, uv);
        } else {
            _Pragma("unroll") for (int r = 0; r < 4; ++r) {
                const int col = base + r;
                uv[r] = (col < split_c) ? npu_dequant(crow[col], scale, ws[half + col]) : bf16_bits_to_f32(arow[half + col]); } }
        float v[4];
        _Pragma("unroll") for (int r = 0; r < 4; ++r) {
            const float sig = 1.0f / (1.0f + expf(-gv[r]));
            const float sv = bf16_bits_to_f32(f32_to_bf16_bits(gv[r] * sig));
            v[r] = bf16_bits_to_f32(f32_to_bf16_bits(sv * uv[r])); }
        h256_rot4col(u, v, sh[set]);
        _Pragma("unroll") for (int r = 0; r < 4; ++r) {
            rot[rnd * 4 + r] = v[r];
            local_max = fmaxf(local_max, fabsf(v[r])); }
        __syncthreads(); }
    const float s = row_act_scale(local_max, warp_max, &row_scale, tid, lane);
    if (tid == 0) xs_out[row] = s;
    const float inv = 1.0f / s;
    signed char* qrow = qx + (long long)row * q_ld;
    const bool q4 = ((unsigned long long)(const void*)qrow & 3ull) == 0;
    _Pragma("unroll") for (int rnd = 0; rnd < NRND; ++rnd) {
        const int base = ((rnd * 4 + set) << 8) + 4 * u;
        signed char qb[4];
        _Pragma("unroll") for (int r = 0; r < 4; ++r) {
            const float q = round_away(rot[rnd * 4 + r] * inv);
            qb[r] = (signed char)fminf(fmaxf(q, -127.0f), 127.0f); }
        if (q4) {
            const unsigned int pk = (unsigned int)(unsigned char)qb[0] |
                                    ((unsigned int)(unsigned char)qb[1] << 8) |
                                    ((unsigned int)(unsigned char)qb[2] << 16) |
                                    ((unsigned int)(unsigned char)qb[3] << 24);
            *reinterpret_cast<unsigned int*>(qrow + base) = pk;
        } else {
            _Pragma("unroll") for (int r = 0; r < 4; ++r) qrow[base + r] = qb[r]; } }
}
__global__ void qk_norm_rope_kernel(unsigned short* __restrict__ qkv_a, const int* __restrict__ qkv_b,
                                    const float* __restrict__ xs, const float* __restrict__ ws,
                                    const unsigned short* __restrict__ q_norm,
                                    const unsigned short* __restrict__ k_norm, const unsigned short* __restrict__ cos_sin,
                                    int rows, int heads, int inner, float eps, int do_rope,
                                    long long ld_a, long long ld_b, int split) {
    constexpr int HD = 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gwarp = blockIdx.x * (blockDim.x >> 5) + warp, nwarps = gridDim.x * (blockDim.x >> 5);
    __shared__ float sh[8][HD];
    const long long tasks = (long long)rows * heads * 2;
    for (long long ti = gwarp; ti < tasks; ti += nwarps) {
        const int is_k = (int)(ti & 1), head = (int)((ti >> 1) % heads);
        const long long row = (ti >> 1) / heads;
        const int col_base = (is_k ? inner : 0) + head * HD;
        unsigned short* base = qkv_a + row * ld_a + col_base;
        const int* src_b = nullptr;
        if (col_base < split) {
            src_b = qkv_b + row * ld_b + col_base; }
        const unsigned short* w = is_k ? k_norm : q_norm;
        const float scale = xs ? xs[row] : 1.0f;
        auto rd = [&](int i) -> float {
            return src_b ? npu_dequant(src_b[i], scale, ws[col_base + i]) : bf16_bits_to_f32(base[i]); };
        const float x0 = rd(lane), x1 = rd(lane + 32), x2 = rd(lane + 64), x3 = rd(lane + 96);
        const float inv = rsqrtf(warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) / (float)HD + eps);
        float* buf = sh[warp];
        buf[lane] = bf16_bits_to_f32(f32_to_bf16_bits(x0 * inv * bf16_bits_to_f32(w[lane])));
        buf[lane + 32] = bf16_bits_to_f32(f32_to_bf16_bits(x1 * inv * bf16_bits_to_f32(w[lane + 32])));
        buf[lane + 64] = bf16_bits_to_f32(f32_to_bf16_bits(x2 * inv * bf16_bits_to_f32(w[lane + 64])));
        buf[lane + 96] = bf16_bits_to_f32(f32_to_bf16_bits(x3 * inv * bf16_bits_to_f32(w[lane + 96])));
        __syncwarp();
        if (do_rope) {
    _Pragma("unroll") for (int pass = 0; pass < 2; ++pass) {
                const int f = lane + pass * 32;
                if (f < 48) {
                    const float a = buf[f], b = buf[f + 48];
                    const unsigned short* cache = cos_sin + row * 96;
                    const float c = bf16_bits_to_f32(cache[f]), sn = bf16_bits_to_f32(cache[48 + f]);
                    const float t0 = bf16_bits_to_f32(f32_to_bf16_bits(a * c)), t1 = bf16_bits_to_f32(f32_to_bf16_bits(-b * sn));
                    const float u0 = bf16_bits_to_f32(f32_to_bf16_bits(b * c)), u1 = bf16_bits_to_f32(f32_to_bf16_bits(a * sn));
                    base[f] = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(t0 + t1)));
                    base[f + 48] = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(u0 + u1))); } }
            base[96 + lane] = f32_to_bf16_bits(buf[96 + lane]);
        } else {
            base[lane] = f32_to_bf16_bits(buf[lane]);
            base[lane + 32] = f32_to_bf16_bits(buf[lane + 32]);
            base[lane + 64] = f32_to_bf16_bits(buf[lane + 64]);
            base[lane + 96] = f32_to_bf16_bits(buf[lane + 96]); }
        __syncwarp(); } }
typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16bf load_frag_bf16_full(const unsigned short* p) { return *reinterpret_cast<const v16bf*>(p); }
__device__ __forceinline__ v8f wmma_bf16(v16bf a, v16bf b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c); }
__device__ __forceinline__ v8f v8f_zero() { v8f z = {0, 0, 0, 0, 0, 0, 0, 0}; return z; }
__device__ __forceinline__ float exp2_raw(float x) { float r; asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x)); return r; }
constexpr int A2_HD = 128, A2_KT = 32, A2_WARPS = 16, A2_QROWS = A2_WARPS * 16;
constexpr int A2_LDK = 136;  // sK row stride (bf16), 16B aligned
constexpr int A2_LDV = 40;   // sV/sP row stride (bf16), 32 + 8 pad
// Blocked V^T pre-transpose: vt[head][kt][dim][key] (128x32 bf16 = 8KB per 32-key
// tile, contiguous), 8 key tiles per block. Keys >= rows are zero-padded.
__global__ void v_transpose_kernel(const unsigned short* __restrict__ qkv, unsigned short* __restrict__ vt,
                                   int rows, int heads, int ld, int v_offset, int ntiles) {
    const int head = blockIdx.y, tid = threadIdx.x;
    __shared__ __align__(32) unsigned short sT[A2_KT * A2_LDK];
    const unsigned short* v_ptr = qkv + (long long)v_offset + head * A2_HD;
    for (int t = 0; t < 8; ++t) {
        const int kt = blockIdx.x * 8 + t;
        if (kt >= ntiles) return;
        const int key0 = kt * A2_KT;
    _Pragma("unroll") for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256, row = idx >> 4, seg = idx & 15;
            int4 v = make_int4(0, 0, 0, 0);
            if (key0 + row < rows) v = *reinterpret_cast<const int4*>(v_ptr + (long long)(key0 + row) * ld + seg * 8);
            *reinterpret_cast<int4*>(&sT[row * A2_LDK + seg * 8]) = v; }
        __syncthreads();
        unsigned short* dst = vt + ((long long)head * ntiles + kt) * (A2_HD * A2_KT);
        const int d = tid >> 1, kh = (tid & 1) * 16;
        unsigned short buf[16];
    _Pragma("unroll") for (int k = 0; k < 16; ++k) buf[k] = sT[(kh + k) * A2_LDK + d];
        *reinterpret_cast<int4*>(dst + d * A2_KT + kh) = *reinterpret_cast<const int4*>(buf);
        *reinterpret_cast<int4*>(dst + d * A2_KT + kh + 8) = *reinterpret_cast<const int4*>(buf + 8);
        __syncthreads(); } }
// Packed attention: 512 threads / 16 warps, 256 Q rows per tile, KT=32 keys,
// double-buffered sK/sV with register prefetch, V^T read from the blocked buffer.
__global__ void __launch_bounds__(512, 1)
attention_packed_kernel(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ vt,
                        unsigned short* __restrict__ out, const int* __restrict__ tile_desc, int heads,
                        int ld, int out_stride, int k_offset, int v_offset, int vt_tiles, int xbar) {
    const int tile = blockIdx.x, head = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p = lane >> 4, n = lane & 15;
    const int q_start = tile_desc[tile * 3 + 0], key_start = tile_desc[tile * 3 + 1], key_end = tile_desc[tile * 3 + 2];
    const int q_row0 = q_start + warp * 16;
    const int q_col = head * A2_HD, k_col = k_offset + head * A2_HD;
    const unsigned short* q_base = qkv + q_col;
    const unsigned short* k_ptr = qkv + k_col;
    const unsigned short* vt_head = vt + (long long)head * vt_tiles * (A2_HD * A2_KT);
    unsigned short* out_ptr = out + (long long)q_row0 * out_stride + (long long)head * A2_HD;
    __shared__ __align__(32) unsigned short sK[2][A2_KT * A2_LDK];
    __shared__ __align__(32) unsigned short sV[2][A2_HD * A2_LDV];
    __shared__ __align__(32) unsigned short sP[A2_WARPS][16 * A2_LDV];
    const float c = 0.08838834764831845f * 1.4426950408889634f;  // scale * log2(e)
    const int kt0 = key_start / A2_KT, kt1 = (key_end + A2_KT - 1) / A2_KT, n_tiles = kt1 - kt0;
    v16bf qf[8];
    {
        const int qr = (q_row0 + n < key_end) ? (q_row0 + n) : q_start;
        const unsigned short* qrow = q_base + (long long)qr * ld;
    _Pragma("unroll") for (int kk = 0; kk < 8; ++kk) qf[kk] = load_frag_bf16_full(qrow + kk * 16);
    }
    v8f of[8];
    _Pragma("unroll") for (int j = 0; j < 8; ++j) of[j] = v8f_zero();
    float row_m = -1e30f, row_l = 0.0f;
    const int lrow = tid >> 4, lseg = tid & 15, vd = tid >> 2, vk = (tid & 3) * 8;
    int4 kreg, vreg;
    auto prefetch = [&](int kt) {
        const int key = kt * A2_KT + lrow;
        kreg = (key < key_end) ? *reinterpret_cast<const int4*>(k_ptr + (long long)key * ld + lseg * 8) : make_int4(0, 0, 0, 0);
        vreg = *reinterpret_cast<const int4*>(vt_head + (long long)kt * (A2_HD * A2_KT) + tid * 8); };
    prefetch(kt0);
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = kt0 + it, cur = it & 1;
        *reinterpret_cast<int4*>(&sK[cur][lrow * A2_LDK + lseg * 8]) = kreg;
        *reinterpret_cast<int4*>(&sV[cur][vd * A2_LDV + vk]) = vreg;
        __syncthreads();
        // Barrier diagnostic: `xbar` extra __syncthreads() per key tile (numerically
        // inert) measures whether per-tile sync frequency is the 41% gap. 0 = off.
        for (int xb = 0; xb < xbar; ++xb) __syncthreads();
        // Split prefetch: K of the next tile issues before QK, V^T before PV,
        // spreading the load issue pressure across the two wmma phases.
        int4 knext = kreg, vnext = vreg;
        if (it + 1 < n_tiles) {
            const int key = (kt + 1) * A2_KT + lrow;
            knext = (key < key_end) ? *reinterpret_cast<const int4*>(k_ptr + (long long)key * ld + lseg * 8) : make_int4(0, 0, 0, 0); }
        const int key0 = kt * A2_KT;
        v8f sfT[2];
    _Pragma("unroll") for (int j = 0; j < 2; ++j) sfT[j] = v8f_zero();
    _Pragma("unroll") for (int kk = 0; kk < 8; ++kk) {
            v16bf kf[2];
    _Pragma("unroll") for (int j = 0; j < 2; ++j) kf[j] = load_frag_bf16_full(&sK[cur][(j * 16 + n) * A2_LDK + kk * 16]);
    _Pragma("unroll") for (int j = 0; j < 2; ++j) sfT[j] = wmma_bf16(kf[j], qf[kk], sfT[j]); }
        if (!(key0 >= key_start && key0 + A2_KT <= key_end)) {
            const int lo = key_start - key0, hi = key_end - key0;
    _Pragma("unroll") for (int j = 0; j < 2; ++j)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
                const int key = j * 16 + 2 * e + p;
                if (key < lo || key >= hi) sfT[j][e] = -1e30f; } }
        float tmax = -1e30f;
    _Pragma("unroll") for (int j = 0; j < 2; ++j)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) tmax = fmaxf(tmax, sfT[j][e]);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32)) * c;
        const float mn = fmaxf(row_m, tmax), alpha = exp2_raw(row_m - mn);
        row_m = mn;
        row_l *= alpha;
        // Unconditional rescale: branch-free FMA chain overlaps the wmma pipe
        // better than the divergent `__any(alpha < 1)` guard (measured ~10%).
    _Pragma("unroll") for (int j = 0; j < 8; ++j)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) of[j][e] *= alpha;
        float lsum = 0.0f;
        unsigned short* sPw = sP[warp];
    _Pragma("unroll") for (int j = 0; j < 2; ++j)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            const float pv = exp2_raw(fmaf(sfT[j][e], c, -mn));
            lsum += pv;
            sPw[n * A2_LDV + j * 16 + 2 * e + p] = f32_to_bf16_bits(pv); }
        row_l += lsum + __shfl_xor(lsum, 16, 32);
        __syncwarp();
        if (it + 1 < n_tiles) {
            vnext = *reinterpret_cast<const int4*>(vt_head + (long long)(kt + 1) * (A2_HD * A2_KT) + tid * 8); }
        kreg = knext; vreg = vnext;
    _Pragma("unroll") for (int kk = 0; kk < 2; ++kk) {
            const v16bf pb = load_frag_bf16_full(&sPw[n * A2_LDV + kk * 16]);
    _Pragma("unroll") for (int j0 = 0; j0 < 8; j0 += 4) {
                v16bf vf[4];
    _Pragma("unroll") for (int j = 0; j < 4; ++j) vf[j] = load_frag_bf16_full(&sV[cur][((j0 + j) * 16 + n) * A2_LDV + kk * 16]);
    _Pragma("unroll") for (int j = 0; j < 4; ++j) of[j0 + j] = wmma_bf16(vf[j], pb, of[j0 + j]); } } }
    const float inv_l = 1.0f / row_l;
    _Pragma("unroll") for (int j = 0; j < 8; ++j)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
        const int m = j * 16 + 2 * e + p;
        if (q_row0 + n < key_end) out_ptr[(long long)n * out_stride + m] = f32_to_bf16_bits(of[j][e] * inv_l); }
}
constexpr int GBM = 256, GBN = 256, GBK = 32, GTHREADS = 512, G_LDA = 40;  // 32 + 8 bf16 pad (80B)
__global__ void __launch_bounds__(GTHREADS, 1)
bf16_linear_kernel(const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
                   const unsigned short* __restrict__ bias, unsigned short* __restrict__ out, int M, int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1, p = lane >> 4, n16 = lane & 15;
    const int m0 = blockIdx.y * GBM, n0 = blockIdx.x * GBN;
    __shared__ __align__(32) unsigned short sA[GBM * G_LDA], sB[GBN * G_LDA];
    v8f acc[2][8];
    _Pragma("unroll") for (int i = 0; i < 2; ++i)
    _Pragma("unroll") for (int j = 0; j < 8; ++j) acc[i][j] = v8f_zero();
    const bool fast = (m0 + GBM <= M) && (n0 + GBN <= N) && ((K & (GBK - 1)) == 0);
    int4 va[2], vw[2];
    auto store = [&]() {
        const int row = tid >> 2, seg = tid & 3;
        *reinterpret_cast<int4*>(&sA[row * G_LDA + seg * 8]) = va[0];
        *reinterpret_cast<int4*>(&sA[(row + 128) * G_LDA + seg * 8]) = va[1];
        *reinterpret_cast<int4*>(&sB[row * G_LDA + seg * 8]) = vw[0];
        *reinterpret_cast<int4*>(&sB[(row + 128) * G_LDA + seg * 8]) = vw[1]; };
    auto body = [&]() {
    _Pragma("unroll 1") for (int ks = 0; ks < 2; ++ks) {
            v16bf fa0 = load_frag_bf16_full(&sA[(warp_m * 32 + n16) * G_LDA + ks * 16]);
            v16bf fa1 = load_frag_bf16_full(&sA[(warp_m * 32 + 16 + n16) * G_LDA + ks * 16]);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
                v16bf fb = load_frag_bf16_full(&sB[(warp_n * 128 + j * 16 + n16) * G_LDA + ks * 16]);
                acc[0][j] = wmma_bf16(fa0, fb, acc[0][j]);
                acc[1][j] = wmma_bf16(fa1, fb, acc[1][j]); } }
    };
    if (fast) {
        const int row = tid >> 2, seg = tid & 3;
        const unsigned short* a0 = A + (long long)(m0 + row) * K + seg * 8;
        const unsigned short* w0 = W + (long long)(n0 + row) * K + seg * 8;
        const int nk = K / GBK;
        auto fetch = [&](int kt) {
            const long long off = (long long)kt * GBK;
            va[0] = *reinterpret_cast<const int4*>(a0 + off);
            va[1] = *reinterpret_cast<const int4*>(a0 + 128LL * K + off);
            vw[0] = *reinterpret_cast<const int4*>(w0 + off);
            vw[1] = *reinterpret_cast<const int4*>(w0 + 128LL * K + off); };
        fetch(0);
        store();
        __syncthreads();
        for (int kt = 0; kt < nk; ++kt) {
            if (kt + 1 < nk) fetch(kt + 1);
            body();
            if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); } }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
            const int col = n0 + warp_n * 128 + j * 16 + n16;
            const float b = bias ? bf16_bits_to_f32(bias[col]) : 0.0f;
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {
                unsigned short* dst = out + (long long)(m0 + warp_m * 32 + i * 16 + p) * N + col;
    _Pragma("unroll") for (int e = 0; e < 8; ++e) dst[e * 2LL * N] = f32_to_bf16_bits(acc[i][j][e] + b); } }
        return; }
    const int nk = (K + GBK - 1) / GBK;
    auto fetch_gen = [&](int kt) {
        const int k0 = kt * GBK;
    _Pragma("unroll") for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * GTHREADS, row = idx >> 2, seg = idx & 3, koff = k0 + seg * 8;
            va[it] = make_int4(0, 0, 0, 0); vw[it] = make_int4(0, 0, 0, 0);
            if (koff < K) {
                if (m0 + row < M) va[it] = *reinterpret_cast<const int4*>(A + (long long)(m0 + row) * K + koff);
                if (n0 + row < N) vw[it] = *reinterpret_cast<const int4*>(W + (long long)(n0 + row) * K + koff); } }
    };
    fetch_gen(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch_gen(kt + 1);
        body();
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); } }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
        const int col = n0 + warp_n * 128 + j * 16 + n16;
        if (col >= N) continue;
        const float b = bias ? bf16_bits_to_f32(bias[col]) : 0.0f;
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {
            const int row0 = m0 + warp_m * 32 + i * 16 + p;
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
                const int r = row0 + 2 * e;
                if (r < M) out[(long long)r * N + col] = f32_to_bf16_bits(acc[i][j][e] + b); } } }
}
// bf16 linear with tile-major W: [N/256][K/32][256][32] (contiguous 16KB weight
// tiles per K step); requires N % 256 == 0 and K % 32 == 0.
__global__ void __launch_bounds__(GTHREADS, 1)
bf16_linear_tw_kernel(const unsigned short* __restrict__ A, const unsigned short* __restrict__ Wt,
                      const unsigned short* __restrict__ bias, unsigned short* __restrict__ out, int M, int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1, p = lane >> 4, n16 = lane & 15;
    const int m0 = blockIdx.y * GBM, n0 = blockIdx.x * GBN;
    __shared__ __align__(32) unsigned short sA[GBM * G_LDA], sB[GBN * G_LDA];
    v8f acc[2][8];
    _Pragma("unroll") for (int i = 0; i < 2; ++i)
    _Pragma("unroll") for (int j = 0; j < 8; ++j) acc[i][j] = v8f_zero();
    const int nk = K / GBK, row = tid >> 2, seg = tid & 3;
    const bool mfull = m0 + GBM <= M;
    const unsigned short* a0 = A + (long long)(m0 + row) * K + seg * 8;
    const unsigned short* w0 = Wt + (long long)(n0 / GBN) * nk * (GBN * GBK) + row * GBK + seg * 8;
    int4 va[2], vw[2];
    auto fetch = [&](int kt) {
        const long long woff = (long long)kt * (GBN * GBK);
        vw[0] = *reinterpret_cast<const int4*>(w0 + woff);
        vw[1] = *reinterpret_cast<const int4*>(w0 + woff + 128 * GBK);
        if (mfull) {
            const long long off = (long long)kt * GBK;
            va[0] = *reinterpret_cast<const int4*>(a0 + off);
            va[1] = *reinterpret_cast<const int4*>(a0 + 128LL * K + off);
        } else {
            const int koff = kt * GBK + seg * 8;
            va[0] = (m0 + row < M) ? *reinterpret_cast<const int4*>(A + (long long)(m0 + row) * K + koff) : make_int4(0, 0, 0, 0);
            va[1] = (m0 + row + 128 < M) ? *reinterpret_cast<const int4*>(A + (long long)(m0 + row + 128) * K + koff) : make_int4(0, 0, 0, 0); }
    };
    auto store = [&]() {
        *reinterpret_cast<int4*>(&sA[row * G_LDA + seg * 8]) = va[0];
        *reinterpret_cast<int4*>(&sA[(row + 128) * G_LDA + seg * 8]) = va[1];
        *reinterpret_cast<int4*>(&sB[row * G_LDA + seg * 8]) = vw[0];
        *reinterpret_cast<int4*>(&sB[(row + 128) * G_LDA + seg * 8]) = vw[1]; };
    auto body = [&]() {
    _Pragma("unroll 1") for (int ks = 0; ks < 2; ++ks) {
            v16bf fa0 = load_frag_bf16_full(&sA[(warp_m * 32 + n16) * G_LDA + ks * 16]);
            v16bf fa1 = load_frag_bf16_full(&sA[(warp_m * 32 + 16 + n16) * G_LDA + ks * 16]);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
                v16bf fb = load_frag_bf16_full(&sB[(warp_n * 128 + j * 16 + n16) * G_LDA + ks * 16]);
                acc[0][j] = wmma_bf16(fa0, fb, acc[0][j]);
                acc[1][j] = wmma_bf16(fa1, fb, acc[1][j]); } } };
    fetch(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch(kt + 1);
        body();
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); } }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
        const int col = n0 + warp_n * 128 + j * 16 + n16;
        const float b = bias ? bf16_bits_to_f32(bias[col]) : 0.0f;
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {
            const int row0 = m0 + warp_m * 32 + i * 16 + p;
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
                const int r = row0 + 2 * e;
                if (mfull || r < M) out[(long long)r * N + col] = f32_to_bf16_bits(acc[i][j][e] + b); } } }
}
// 512-row M tile variant of bf16_linear_tw: same 256x256 warp grid, but 1024
// threads cover 512 A rows, so each k-slice's two __syncthreads and LDS stores
// are amortised over 2x the wmma work (sA 40KB + sB 20KB = 60KB, still 1 block
// per CU). Numerically identical: same k order and per-fragment accumulation.
constexpr int GBM_BIG = 512, GTHREADS_BIG = 1024;
__global__ void __launch_bounds__(GTHREADS_BIG, 1)
bf16_linear_tw_big_kernel(const unsigned short* __restrict__ A, const unsigned short* __restrict__ Wt,
                          const unsigned short* __restrict__ bias, unsigned short* __restrict__ out,
                          int M, int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1, p = lane >> 4, n16 = lane & 15;
    const int m0 = blockIdx.y * GBM_BIG, n0 = blockIdx.x * GBN;
    __shared__ __align__(32) unsigned short sA[GBM_BIG * G_LDA], sB[GBN * G_LDA];
    v8f acc[2][8];
    _Pragma("unroll") for (int i = 0; i < 2; ++i)
    _Pragma("unroll") for (int j = 0; j < 8; ++j) acc[i][j] = v8f_zero();
    const int nk = K / GBK, row = tid >> 2, seg = tid & 3;
    const bool mfull = m0 + GBM_BIG <= M;
    const unsigned short* a0 = A + (long long)(m0 + row) * K + seg * 8;
    const unsigned short* w0 = Wt + (long long)(n0 / GBN) * nk * (GBN * GBK) + row * GBK + seg * 8;
    int4 va[2], vw;
    auto fetch = [&](int kt) {
        const long long woff = (long long)kt * (GBN * GBK);
        vw = *reinterpret_cast<const int4*>(w0 + woff);
        if (mfull) {
            const long long off = (long long)kt * GBK;
            va[0] = *reinterpret_cast<const int4*>(a0 + off);
            va[1] = *reinterpret_cast<const int4*>(a0 + 256LL * K + off);
        } else {
            const int koff = kt * GBK + seg * 8;
            va[0] = (m0 + row < M) ? *reinterpret_cast<const int4*>(A + (long long)(m0 + row) * K + koff) : make_int4(0, 0, 0, 0);
            va[1] = (m0 + row + 256 < M) ? *reinterpret_cast<const int4*>(A + (long long)(m0 + row + 256) * K + koff) : make_int4(0, 0, 0, 0); }
    };
    auto store = [&]() {
        *reinterpret_cast<int4*>(&sA[row * G_LDA + seg * 8]) = va[0];
        *reinterpret_cast<int4*>(&sA[(row + 256) * G_LDA + seg * 8]) = va[1];
        *reinterpret_cast<int4*>(&sB[row * G_LDA + seg * 8]) = vw; };
    auto body = [&]() {
    _Pragma("unroll 1") for (int ks = 0; ks < 2; ++ks) {
            v16bf fa0 = load_frag_bf16_full(&sA[(warp_m * 32 + n16) * G_LDA + ks * 16]);
            v16bf fa1 = load_frag_bf16_full(&sA[(warp_m * 32 + 16 + n16) * G_LDA + ks * 16]);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
                v16bf fb = load_frag_bf16_full(&sB[(warp_n * 128 + j * 16 + n16) * G_LDA + ks * 16]);
                acc[0][j] = wmma_bf16(fa0, fb, acc[0][j]);
                acc[1][j] = wmma_bf16(fa1, fb, acc[1][j]); } } };
    fetch(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch(kt + 1);
        body();
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); } }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
        const int col = n0 + warp_n * 128 + j * 16 + n16;
        const float b = bias ? bf16_bits_to_f32(bias[col]) : 0.0f;
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {
            const int row0 = m0 + warp_m * 32 + i * 16 + p;
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
                const int r = row0 + 2 * e;
                if (mfull || r < M) out[(long long)r * N + col] = f32_to_bf16_bits(acc[i][j][e] + b); } } }
}
__global__ void vae_qkv_rope_kernel(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ cos_t,                                    const unsigned short* __restrict__ sin_t, unsigned short* __restrict__ q_out,
                                    unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
                                    int s, int heads, float eps) {
    constexpr int HD = 64;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gwarp = blockIdx.x * (blockDim.x >> 5) + warp, nwarps = gridDim.x * (blockDim.x >> 5);
    __shared__ float sh[8][2][HD];
    const long long tasks = (long long)s * heads;
    for (long long ti = gwarp; ti < tasks; ti += nwarps) {
        const int head = (int)(ti % heads);
        const long long tok = ti / heads, out_off = (tok * heads + head) * HD;
        const unsigned short* base = qkv + tok * (3LL * heads * HD) + head * (3 * HD);
        const unsigned short *ctab = cos_t + tok * 16, *stab = sin_t + tok * 16;
        v_out[out_off + lane] = base[128 + lane];
        v_out[out_off + lane + 32] = base[128 + lane + 32];
    _Pragma("unroll") for (int which = 0; which < 2; ++which) {
            const unsigned short* src = base + which * HD;
            unsigned short* dst = (which == 0 ? q_out : k_out) + out_off;
            const float x0 = bf16_bits_to_f32(src[lane]), x1 = bf16_bits_to_f32(src[lane + 32]);
            const float inv = rsqrtf(warp_reduce_sum(x0 * x0 + x1 * x1) / (float)HD + eps);
            float* buf = sh[warp][which];
            buf[lane] = bf16_bits_to_f32(f32_to_bf16_bits(x0 * inv));
            buf[lane + 32] = bf16_bits_to_f32(f32_to_bf16_bits(x1 * inv));
            __syncwarp();
            if (lane < 16) {
                const float a = buf[lane], b = buf[lane + 16], c = bf16_bits_to_f32(ctab[lane]), sn = bf16_bits_to_f32(stab[lane]);
                const float t0 = bf16_bits_to_f32(f32_to_bf16_bits(a * c)), t1 = bf16_bits_to_f32(f32_to_bf16_bits(b * sn));
                const float u0 = bf16_bits_to_f32(f32_to_bf16_bits(b * c)), u1 = bf16_bits_to_f32(f32_to_bf16_bits(a * sn));
                dst[lane] = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(t0 - t1)));
                dst[lane + 16] = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(u0 + u1))); }
            if (lane < 32) dst[32 + lane] = f32_to_bf16_bits(buf[32 + lane]);
            __syncwarp(); } }
}
constexpr int VAWARPS = 4, VAKT = 64, VALD = 72;
__global__ void __launch_bounds__(128, 2)
vae_attention_wmma_kernel(const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
                          const unsigned short* __restrict__ v, unsigned short* __restrict__ out,
                          int s, int heads, int batch) {
    const int head = blockIdx.y, b = blockIdx.z, q_start = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, p = lane >> 4, n = lane & 15;
    const int q_row0 = q_start + warp * 16;
    const long long row_stride = (long long)heads * 64;
    const long long batch_off = (long long)b * s * row_stride + (long long)head * 64;
    const unsigned short* k_base = k + batch_off;
    const unsigned short* v_base = v + batch_off;
    unsigned short* out_ptr = out + batch_off + (long long)q_row0 * row_stride;
    __shared__ __align__(32) unsigned short sK[VAKT * VALD], sV[64 * VALD], sP[VAWARPS][16 * VALD];
    const float scale = 0.125f;
    const int n_tiles = (s + VAKT - 1) / VAKT;
    v16bf qf[4];
    {
        const bool qv = q_row0 + n < s;
        const int qrow = b * s + (qv ? q_row0 + n : 0);
        const unsigned short* qp = q + (long long)qrow * row_stride + (long long)head * 64;
    _Pragma("unroll") for (int kk = 0; kk < 4; ++kk) qf[kk] = load_frag_bf16_full(qp + kk * 16);
    }
    v8f of[4];
    _Pragma("unroll") for (int j = 0; j < 4; ++j) of[j] = v8f_zero();
    float row_m[8], row_l[8];
    _Pragma("unroll") for (int e = 0; e < 8; ++e) { row_m[e] = -1e30f; row_l[e] = 0.0f; }
    for (int kt = 0; kt < n_tiles; ++kt) {
        const int key0 = kt * VAKT;
        int valid = s - key0;
        if (valid > VAKT) valid = VAKT;
    _Pragma("unroll") for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128, row = idx >> 3, seg = idx & 7;
            int4 kv = make_int4(0, 0, 0, 0);
            if (valid == VAKT || row < valid) kv = *reinterpret_cast<const int4*>(k_base + (long long)(key0 + row) * row_stride + seg * 8);
            *reinterpret_cast<int4*>(&sK[row * VALD + seg * 8]) = kv; }
    _Pragma("unroll") for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128, row = idx >> 3, seg = idx & 7;
            int4 vv = make_int4(0, 0, 0, 0);
            if (valid == VAKT || row < valid) vv = *reinterpret_cast<const int4*>(v_base + (long long)(key0 + row) * row_stride + seg * 8);
            const unsigned int w[4] = {(unsigned int)vv.x, (unsigned int)vv.y, (unsigned int)vv.z, (unsigned int)vv.w};
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
                sV[(seg * 8 + 2 * i) * VALD + row] = (unsigned short)(w[i] & 0xffffu);
                sV[(seg * 8 + 2 * i + 1) * VALD + row] = (unsigned short)(w[i] >> 16); } }
        __syncthreads();
        v8f sf[4];
    _Pragma("unroll") for (int j = 0; j < 4; ++j) sf[j] = v8f_zero();
    _Pragma("unroll") for (int kk = 0; kk < 4; ++kk)
    _Pragma("unroll") for (int j = 0; j < 4; ++j) sf[j] = wmma_bf16(qf[kk], load_frag_bf16_full(&sK[(j * 16 + n) * VALD + kk * 16]), sf[j]);
        float msk[4];
    _Pragma("unroll") for (int j = 0; j < 4; ++j) msk[j] = (j * 16 + n < valid) ? 0.0f : -1e30f;
        float tmax[8];
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            float mx = -1e30f;
    _Pragma("unroll") for (int j = 0; j < 4; ++j) mx = fmaxf(mx, sf[j][e] * scale + msk[j]);
            tmax[e] = mx; }
    _Pragma("unroll") for (int off = 1; off < 16; off <<= 1)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) tmax[e] = fmaxf(tmax[e], __shfl_xor(tmax[e], off, 32));
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            const float mold = row_m[e], mn = fmaxf(mold, tmax[e]), a = __expf(mold - mn);
            row_m[e] = mn;
            row_l[e] *= a;
    _Pragma("unroll") for (int j = 0; j < 4; ++j) of[j][e] *= a; }
        float lsum[8];
    _Pragma("unroll") for (int e = 0; e < 8; ++e) lsum[e] = 0.0f;
        unsigned short* sPw = sP[warp];
    _Pragma("unroll") for (int j = 0; j < 4; ++j)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            const float pv = __expf(sf[j][e] * scale + msk[j] - row_m[e]);
            lsum[e] += pv;
            sPw[(2 * e + p) * VALD + j * 16 + n] = f32_to_bf16_bits(pv); }
    _Pragma("unroll") for (int off = 1; off < 16; off <<= 1)
    _Pragma("unroll") for (int e = 0; e < 8; ++e) lsum[e] += __shfl_xor(lsum[e], off, 32);
    _Pragma("unroll") for (int e = 0; e < 8; ++e) row_l[e] += lsum[e];
        __syncwarp();
    _Pragma("unroll") for (int kk = 0; kk < 4; ++kk) {
            const v16bf pa = load_frag_bf16_full(&sPw[n * VALD + kk * 16]);
    _Pragma("unroll") for (int j = 0; j < 4; ++j) of[j] = wmma_bf16(pa, load_frag_bf16_full(&sV[(j * 16 + n) * VALD + kk * 16]), of[j]); }
        __syncthreads(); }
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
        const int col = j * 16 + n;
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            const int m = 2 * e + p;
            if (q_row0 + m < s) out_ptr[(long long)m * row_stride + col] = f32_to_bf16_bits(of[j][e] / row_l[e]); } }
}
__global__ void scale_residual_kernel(const unsigned short* __restrict__ x, const unsigned short* __restrict__ o,
                                      const unsigned short* __restrict__ scale, unsigned short* __restrict__ out,
                                      int rows, int cols) {
    const long long total = (long long)rows * cols;
    const long long i0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i0 >= total) return;
    const int col = (int)(i0 % cols);
    float xv[8], ov[8], sv[8], res[8];
    ld8_bf16(x + i0, xv);
    ld8_bf16(o + i0, ov);
    ld8_bf16(scale + col, sv);
    _Pragma("unroll") for (int e = 0; e < 8; ++e) res[e] = xv[e] + bf16_bits_to_f32(f32_to_bf16_bits(ov[e] * sv[e]));
    st8_bf16(out + i0, res);
}
__global__ void layernorm_kernel(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                                 const unsigned short* __restrict__ b, unsigned short* __restrict__ out,
                                 int rows, int cols, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int t = threadIdx.x, nthreads = blockDim.x;
    __shared__ float red[32];
    const unsigned short* xr = x + (long long)r * cols;
    float sum = 0.0f;
    for (int c = t; c < cols; c += nthreads) sum += bf16_bits_to_f32(xr[c]);
    const float mean = block_reduce_sum(sum, red) / (float)cols;
    __syncthreads();
    float var = 0.0f;
    for (int c = t; c < cols; c += nthreads) { const float d = bf16_bits_to_f32(xr[c]) - mean; var += d * d; }
    const float inv = rsqrtf(block_reduce_sum(var, red) / (float)cols + eps);
    unsigned short* orow = out + (long long)r * cols;
    for (int c = t; c < cols; c += nthreads) {
        orow[c] = f32_to_bf16_bits((bf16_bits_to_f32(xr[c]) - mean) * inv * bf16_bits_to_f32(w[c]) + bf16_bits_to_f32(b[c])); } }
template <bool A_BF16, bool W_BF16, bool OUT_BF16>
__global__ void __launch_bounds__(256)
f32_linear_kernel(const void* __restrict__ A_, const void* __restrict__ W_, const float* __restrict__ bias,
                  void* __restrict__ out_, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4, m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ float sA[BM][BK], sW[BN][BK];
    float acc[4][4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i)
    _Pragma("unroll") for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    const int nk = (K + BK - 1) / BK;
    for (int kt = 0; kt < nk; ++kt) {
        const int k0 = kt * BK;
    _Pragma("unroll") for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256, r = idx >> 4, kk = idx & 15, gm = m0 + r, gn = n0 + r, gk = k0 + kk;
            float v = 0.0f, vw = 0.0f;
            if (gm < M && gk < K) v = A_BF16 ? bf16_bits_to_f32(static_cast<const unsigned short*>(A_)[(long long)gm * K + gk]) : static_cast<const float*>(A_)[(long long)gm * K + gk];
            if (gn < N && gk < K) vw = W_BF16 ? bf16_bits_to_f32(static_cast<const unsigned short*>(W_)[(long long)gn * K + gk]) : static_cast<const float*>(W_)[(long long)gn * K + gk];
            sA[r][kk] = v;
            sW[r][kk] = vw; }
        __syncthreads();
    _Pragma("unroll") for (int kk = 0; kk < BK; ++kk) {
            float a[4], w[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) a[i] = sA[ty * 4 + i][kk];
    _Pragma("unroll") for (int j = 0; j < 4; ++j) w[j] = sW[tx * 4 + j][kk];
    _Pragma("unroll") for (int i = 0; i < 4; ++i)
    _Pragma("unroll") for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * w[j]; }
        __syncthreads(); }
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= M) continue;
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn >= N) continue;
            const float v = acc[i][j] + (bias ? bias[gn] : 0.0f);
            if (OUT_BF16) static_cast<unsigned short*>(out_)[(long long)gm * N + gn] = f32_to_bf16_bits(v);
            else static_cast<float*>(out_)[(long long)gm * N + gn] = v; } } }
__global__ void add_bf16_kernel(const unsigned short* __restrict__ a, const unsigned short* __restrict__ b,
                                unsigned short* __restrict__ out, long long n) {
    const long long i0 = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i0 + 8 <= n) {
        float av[8], bv[8], res[8];
        ld8_bf16(a + i0, av);
        ld8_bf16(b + i0, bv);
        _Pragma("unroll") for (int e = 0; e < 8; ++e) res[e] = av[e] + bv[e];
        st8_bf16(out + i0, res);
    } else {
        for (long long i = i0; i < n; ++i) out[i] = f32_to_bf16_bits(bf16_bits_to_f32(a[i]) + bf16_bits_to_f32(b[i])); }
}
__global__ void adaln_all_kernel(const float* __restrict__ in, const float* __restrict__ W,
                                 const float* __restrict__ b, float* __restrict__ out, int n_blocks) {
    constexpr int H = 5376, OUT_PER_BLOCK = 3 * 6 * H, STRIDE = 6 * 3 * H;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_blocks * OUT_PER_BLOCK) return;
    const int blk = (int)(idx / OUT_PER_BLOCK), j = (int)(idx % OUT_PER_BLOCK);
    const float* wrow = W + (long long)blk * OUT_PER_BLOCK * 8 + (long long)j * 8;
    float acc = b ? b[(long long)blk * OUT_PER_BLOCK + j] : 0.0f;
    _Pragma("unroll") for (int d = 0; d < 8; ++d) acc += in[d] * wrow[d];
    const int h = j % H, t = j / H, p = t % 6, m = t / 6;
    out[(long long)blk * STRIDE + (long long)p * 3 * H + (long long)m * H + h] = acc; }
__global__ void te_qk_norm_rope_kernel(unsigned short* __restrict__ q, unsigned short* __restrict__ k,
                                       const unsigned short* __restrict__ q_norm, const unsigned short* __restrict__ k_norm,
                                       const unsigned short* __restrict__ cos_t, const unsigned short* __restrict__ sin_t,
                                       int rows, int heads, int kv_heads, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gwarp = blockIdx.x * (blockDim.x >> 5) + warp, nwarps = gridDim.x * (blockDim.x >> 5);
    const int q_tasks = rows * heads, tasks = q_tasks + rows * kv_heads;
    for (int ti = gwarp; ti < tasks; ti += nwarps) {
        const bool is_k = ti >= q_tasks;
        const int nh = is_k ? kv_heads : heads, idx = is_k ? ti - q_tasks : ti;
        const int row = idx / nh, h = idx - row * nh;
        unsigned short* base = (is_k ? k : q) + ((long long)row * nh + h) * 128;
        const unsigned short* w = is_k ? k_norm : q_norm;
        const float x0 = bf16_bits_to_f32(base[lane]), x1 = bf16_bits_to_f32(base[lane + 32]);
        const float x2 = bf16_bits_to_f32(base[lane + 64]), x3 = bf16_bits_to_f32(base[lane + 96]);
        const float inv = rsqrtf(warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + eps);
        const float y0 = bf16_bits_to_f32(f32_to_bf16_bits(x0 * inv * bf16_bits_to_f32(w[lane])));
        const float y1 = bf16_bits_to_f32(f32_to_bf16_bits(x1 * inv * bf16_bits_to_f32(w[lane + 32])));
        const float y2 = bf16_bits_to_f32(f32_to_bf16_bits(x2 * inv * bf16_bits_to_f32(w[lane + 64])));
        const float y3 = bf16_bits_to_f32(f32_to_bf16_bits(x3 * inv * bf16_bits_to_f32(w[lane + 96])));
        const unsigned short* cs = cos_t + row * 64;
        const unsigned short* sn = sin_t + row * 64;
        auto rope = [&](float a, float b, int f) {
            const float c = bf16_bits_to_f32(cs[f]), s = bf16_bits_to_f32(sn[f]);
            const float t0 = bf16_bits_to_f32(f32_to_bf16_bits(a * c)), t1 = bf16_bits_to_f32(f32_to_bf16_bits(-b * s));
            const float u0 = bf16_bits_to_f32(f32_to_bf16_bits(b * c)), u1 = bf16_bits_to_f32(f32_to_bf16_bits(a * s));
            base[f] = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(t0 + t1)));
            base[f + 64] = f32_to_bf16_bits(bf16_bits_to_f32(f32_to_bf16_bits(u0 + u1))); };
        rope(y0, y2, lane);
        rope(y1, y3, lane + 32); }
}
__global__ void te_attention_causal_gqa_kernel(const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
                                               const unsigned short* __restrict__ v, unsigned short* __restrict__ out,
                                               int rows, int heads, int kv_heads) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gwarp = blockIdx.x * (blockDim.x >> 5) + warp, nwarps = gridDim.x * (blockDim.x >> 5);
    const int tasks = rows * heads, group = heads / kv_heads;
    const float c = 0.08838834764831845f * 1.4426950408889634f;
    for (int ti = gwarp; ti < tasks; ti += nwarps) {
        const int h = ti % heads, row = ti / heads, kvh = h / group;
        const unsigned short* qb = q + ((long long)row * heads + h) * 128;
        const float q0 = bf16_bits_to_f32(qb[lane]), q1 = bf16_bits_to_f32(qb[lane + 32]);
        const float q2 = bf16_bits_to_f32(qb[lane + 64]), q3 = bf16_bits_to_f32(qb[lane + 96]);
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0, m = -1e30f, l = 0;
        for (int j = 0; j <= row; ++j) {
            const long long base = ((long long)j * kv_heads + kvh) * 128;
            const float d = q0 * bf16_bits_to_f32(k[base + lane]) + q1 * bf16_bits_to_f32(k[base + lane + 32])
                          + q2 * bf16_bits_to_f32(k[base + lane + 64]) + q3 * bf16_bits_to_f32(k[base + lane + 96]);
            const float logit = warp_reduce_sum(d) * c;
            const float mn = fmaxf(m, logit), a = exp2_raw(m - mn), p = exp2_raw(logit - mn);
            o0 = o0 * a + p * bf16_bits_to_f32(v[base + lane]);
            o1 = o1 * a + p * bf16_bits_to_f32(v[base + lane + 32]);
            o2 = o2 * a + p * bf16_bits_to_f32(v[base + lane + 64]);
            o3 = o3 * a + p * bf16_bits_to_f32(v[base + lane + 96]);
            l = l * a + p;
            m = mn; }
        const float inv = 1.0f / l;
        unsigned short* ob = out + ((long long)row * heads + h) * 128;
        ob[lane] = f32_to_bf16_bits(o0 * inv);
        ob[lane + 32] = f32_to_bf16_bits(o1 * inv);
        ob[lane + 64] = f32_to_bf16_bits(o2 * inv);
        ob[lane + 96] = f32_to_bf16_bits(o3 * inv); }
}
__global__ void te_swiglu_kernel(const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up,
                                 unsigned short* __restrict__ out, int rows, int cols) {
    const int r = blockIdx.x, t = threadIdx.x, nthreads = blockDim.x;
    if (r >= rows) return;
    const unsigned short* gr = gate + (long long)r * cols, *ur = up + (long long)r * cols;
    unsigned short* orow = out + (long long)r * cols;
    for (int c0 = t * 8; c0 < cols; c0 += nthreads * 8) {
        float g[8], u[8], o[8];
        ld8_bf16(gr + c0, g);
        ld8_bf16(ur + c0, u);
    _Pragma("unroll") for (int e = 0; e < 8; ++e) {
            const float sv = bf16_bits_to_f32(f32_to_bf16_bits(g[e] / (1.0f + expf(-g[e]))));
            o[e] = sv * u[e]; }
        st8_bf16(orow + c0, o); }
}
struct IgpuCtx {
    hipStream_t stream = nullptr;
};
}  // namespace
extern "C" {
const char* tandem_igpu_last_error(void) { return g_last_error.c_str(); }
void* tandem_igpu_create(char* err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    auto* ctx = new IgpuCtx();
    hipError_t e = hipStreamCreate(&ctx->stream);
    if (e != hipSuccess) {
        std::string msg = std::string("hipStreamCreate: ") + hipGetErrorString(e);
        set_error(msg);
        if (err && err_len) std::snprintf(err, err_len, "%s", msg.c_str());
        delete ctx;
        return nullptr; }
    return ctx; }
void tandem_igpu_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    if (ctx->stream) (void)hipStreamDestroy(ctx->stream);
    delete ctx; }
int tandem_igpu_alloc_dev(void* handle, size_t bytes, void** out_ptr) {
    (void)handle;
    if (!out_ptr) return -1;
    if (bytes == 0) { set_error("hipMalloc: zero-byte allocation"); return -1; }
    void* p = nullptr;
    hipError_t e = hipMalloc(&p, bytes);
    if (e != hipSuccess) { set_error(std::string("hipMalloc: ") + hipGetErrorString(e)); return -(int)e; }
    *out_ptr = p;
    return 0; }
int tandem_igpu_free_dev(void* handle, void* ptr) {
    (void)handle;
    if (!ptr) return 0;
    hipError_t e = hipFree(ptr);
    return e == hipSuccess ? 0 : -(int)e; }
static int copy_async(void* handle, void* dst, const void* src, size_t bytes, hipMemcpyKind kind, const char* what) {
    if (!handle || !dst || !src) return -1;
    if (bytes == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    hipError_t e = hipMemcpyAsync(dst, src, bytes, kind, ctx->stream);
    if (e != hipSuccess) { set_error(std::string(what) + ": " + hipGetErrorString(e)); return -(int)e; }
    return 0; }
int tandem_igpu_copy_h2d(void* handle, void* dst, const void* src, size_t bytes) {
    return copy_async(handle, dst, src, bytes, hipMemcpyHostToDevice, "hipMemcpyAsync h2d"); }
int tandem_igpu_copy_d2h(void* handle, void* dst, const void* src, size_t bytes) {
    return copy_async(handle, dst, src, bytes, hipMemcpyDeviceToHost, "hipMemcpyAsync d2h"); }
int tandem_igpu_memset(void* handle, void* dst, int value, size_t bytes) {
    if (!handle || !dst) return -1;
    if (bytes == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    hipError_t e = hipMemsetAsync(dst, value, bytes, ctx->stream);
    if (e != hipSuccess) { set_error(std::string("hipMemsetAsync: ") + hipGetErrorString(e)); return -(int)e; }
    return 0; }
static int alloc_host(size_t bytes, void** out_ptr, bool zero) {
    if (!out_ptr) return -1;
    if (bytes == 0) { set_error("hipHostMalloc: zero-byte allocation"); return -1; }
    void* p = nullptr;
    hipError_t e = hipHostMalloc(&p, bytes, hipHostMallocDefault);
    if (e != hipSuccess) { set_error(std::string("hipHostMalloc: ") + hipGetErrorString(e)); return -(int)e; }
    if (zero) std::memset(p, 0, bytes);
    *out_ptr = p;
    return 0; }
int tandem_igpu_host_register(const void* ptr, size_t bytes) {
    hipError_t e = hipHostRegister(const_cast<void*>(ptr), bytes, hipHostRegisterDefault);
    if (e != hipSuccess) { set_error(std::string("hipHostRegister: ") + hipGetErrorString(e)); return -(int)e; }
    return 0; }
int tandem_igpu_host_unregister(const void* ptr) {
    hipError_t e = hipHostUnregister(const_cast<void*>(ptr));
    if (e != hipSuccess) { set_error(std::string("hipHostUnregister: ") + hipGetErrorString(e)); return -(int)e; }
    return 0; }
int tandem_igpu_alloc(void* handle, size_t bytes, void** out_ptr) { (void)handle; return alloc_host(bytes, out_ptr, true); }
int tandem_igpu_alloc_raw(void* handle, size_t bytes, void** out_ptr) { (void)handle; return alloc_host(bytes, out_ptr, false); }
int tandem_igpu_free(void* handle, void* ptr) {
    (void)handle;
    if (!ptr) return 0;
    hipError_t e = hipHostFree(ptr);
    return e == hipSuccess ? 0 : -(int)e; }
int tandem_igpu_sync(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    hipError_t e = hipStreamSynchronize(ctx->stream);
    if (e != hipSuccess) { set_error(std::string("hipStreamSynchronize: ") + hipGetErrorString(e)); return -(int)e; }
    return 0; }
static int launch_check(const char* name) {
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) { set_error(std::string(name) + " launch: " + hipGetErrorString(e)); return -(int)e; }
    return 0; }
int tandem_igpu_rotate_quantize_ld(void* handle, const void* x_bf16, void* qx_i8, void* xs_f32, int m, int k, long long q_ld) {
    if (!handle || !x_bf16 || !qx_i8 || !xs_f32) return -1;
    if (m < 0 || k <= 0 || (k & 255) != 0) { set_error("rotate_quantize: requires m >= 0 and K a positive multiple of 256"); return -2; }
    if (q_ld <= 0) q_ld = k;
    if (q_ld < k) { set_error("rotate_quantize: q_ld must be >= k"); return -2; }
    if (m == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    const auto* xp = (const unsigned short*)x_bf16;
    auto* qp = (signed char*)qx_i8;
    auto* sp = (float*)xs_f32;
    switch (k >> 8) {
        case 20: rotate_quantize_t_kernel<20><<<m, 256, 0, ctx->stream>>>(xp, qp, sp, m, k, q_ld); break;
        case 21: rotate_quantize_t_kernel<21><<<m, 256, 0, ctx->stream>>>(xp, qp, sp, m, k, q_ld); break;
        case 28: rotate_quantize_t_kernel<28><<<m, 256, 0, ctx->stream>>>(xp, qp, sp, m, k, q_ld); break;
        case 32: rotate_quantize_t_kernel<32><<<m, 256, 0, ctx->stream>>>(xp, qp, sp, m, k, q_ld); break;
        case 56: rotate_quantize_t_kernel<56><<<m, 256, 0, ctx->stream>>>(xp, qp, sp, m, k, q_ld); break;
        default: rotate_quantize_kernel<<<m, 256, 0, ctx->stream>>>(xp, qp, sp, m, k, q_ld); break; }
    return launch_check("rotate_quantize"); }
int tandem_igpu_rotate_quantize(void* handle, const void* x_bf16, void* qx_i8, void* xs_f32, int m, int k) {
    return tandem_igpu_rotate_quantize_ld(handle, x_bf16, qx_i8, xs_f32, m, k, k); }
int tandem_igpu_int8_linear_ld(void* handle, const void* qx, const void* qw, const void* xs, const void* ws,
                           void* out_bf16, int m, int n, int k, long long out_ld, long long a_ld,
                           void* vt, int v_start, int vt_tiles) {
    if (!handle || !qx || !qw || !xs || !ws || !out_bf16) return -1;
    if (m < 0 || k <= 0 || n <= 0 || (k % BK) != 0 || (n % 128) != 0) {
        set_error("int8_linear: requires m >= 0, K a positive multiple of 128 and N a positive multiple of 128");
        return -2; }
    if (out_ld <= 0) out_ld = n;
    if (out_ld < n) { set_error("int8_linear: out_ld must be >= n"); return -2; }
    if (a_ld <= 0) a_ld = k;
    if (a_ld < k) { set_error("int8_linear: a_ld must be >= k"); return -2; }
    if (vt && (v_start < 0 || vt_tiles <= 0 || (v_start & 127) != 0)) {
        set_error("int8_linear: invalid V^T sink parameters");
        return -2; }
    if (m == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM, 1);
    int8_linear_kernel<<<grid, THREADS, 0, ctx->stream>>>(
        (const signed char*)qx, (const signed char*)qw, (const float*)xs, (const float*)ws, (unsigned short*)out_bf16, m, n, k, out_ld, a_ld,
        (unsigned short*)vt, v_start, vt_tiles);
    return launch_check("int8_linear"); }
int tandem_igpu_int8_linear(void* handle, const void* qx, const void* qw, const void* xs, const void* ws, void* out_bf16, int m, int n, int k) {
    return tandem_igpu_int8_linear_ld(handle, qx, qw, xs, ws, out_bf16, m, n, k, n, k, nullptr, 0, 0); }
int tandem_igpu_modulate_rmsnorm(void* handle, const void* x, const void* w, const void* shift, const void* scale,
                             const void* idx, void* out, int rows, int cols, float eps) {
    if (!handle || !x || !w || !shift || !scale || !idx || !out) return -1;
    if (rows < 0 || cols <= 0) return -2;
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    modulate_rmsnorm_kernel<<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)x, (const unsigned short*)w, (const float*)shift, (const float*)scale,
        (const int*)idx, (unsigned short*)out, rows, cols, eps);
    return launch_check("modulate_rmsnorm"); }
int tandem_igpu_rmsnorm(void* handle, const void* x, const void* w, void* out, int rows, int cols, float eps) {
    if (!handle || !x || !out) return -1;
    if (rows < 0 || cols <= 0) return -2;
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    rmsnorm_kernel<<<rows, 256, 0, ctx->stream>>>((const unsigned short*)x, (const unsigned short*)w, (unsigned short*)out, rows, cols, eps, w ? 1 : 0);
    return launch_check("rmsnorm"); }
int tandem_igpu_gate_residual_split(void* handle, const void* x, const void* gate, const void* other_a, const void* xs,
                                const void* other_b, const void* ws, const void* idx, void* out, int rows, int cols, int split) {
    if (!handle || !x || !gate || !other_a || !idx || !out) return -1;
    if (rows < 0 || cols <= 0 || split < 0 || split > cols || (cols & 7) != 0 || (split & 7) != 0) {
        set_error("gate_residual: requires rows >= 0, cols a positive multiple of 8 and split a multiple of 8");
        return -2; }
    if (split > 0 && (!xs || !other_b || !ws)) return -1;
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    gate_residual_kernel<<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)x, (const float*)gate, (const unsigned short*)other_a, (const float*)xs,
        (const int*)(other_b ? other_b : other_a), (const float*)ws, (const int*)idx, (unsigned short*)out, rows, cols, split);
    return launch_check("gate_residual"); }
int tandem_igpu_gate_residual(void* handle, const void* x, const void* gate, const void* other, const void* idx, void* out, int rows, int cols) {
    return tandem_igpu_gate_residual_split(handle, x, gate, other, nullptr, nullptr, nullptr, idx, out, rows, cols, 0); }
int tandem_igpu_silu_mul_split(void* handle, const void* hidden_a, const void* hidden_b, const void* xs, const void* ws, void* out,
                           int rows, int half, long long ld_a, long long ld_b, int split) {
    if (!handle || !hidden_a || !out) return -1;
    if (rows < 0 || half <= 0) return -2;
    if (rows == 0) return 0;
    if (split > 0 && (!hidden_b || !xs || !ws)) return -1;
    if (ld_a <= 0) ld_a = 2LL * half;
    if (ld_b <= 0) ld_b = split;
    if (ld_a < 2LL * half || (split > 0 && (split > 2 * half || ld_b < split))) { set_error("silu_mul: invalid split/ld"); return -2; }
    if ((half & 7) != 0 || (ld_a & 7) != 0 || (split > 0 && ((split & 7) != 0 || (ld_b & 7) != 0))) {
        set_error("silu_mul: half/ld/split must be multiples of 8");
        return -2; }
    auto* ctx = static_cast<IgpuCtx*>(handle);
    silu_mul_kernel<<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)hidden_a, (const int*)hidden_b, (const float*)xs, (const float*)ws,
        (unsigned short*)out, rows, half, ld_a, ld_b, split);
    return launch_check("silu_mul"); }
int tandem_igpu_silu_mul(void* handle, const void* hidden, void* out, int rows, int half) {
    return tandem_igpu_silu_mul_split(handle, hidden, nullptr, nullptr, nullptr, out, rows, half, 2LL * half, 0, 0); }
int tandem_igpu_modulate_rotq(void* handle, const void* x, const void* w, const void* shift, const void* scale,
                          const void* idx, void* qx, void* xs, int rows, int cols, float eps) {
    if (!handle || !x || !w || !shift || !scale || !idx || !qx || !xs) return -1;
    if (rows < 0 || cols != 5376) { set_error("modulate_rotq: requires rows >= 0 and cols == 5376 (NG=21)"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    modulate_rotq_kernel<21><<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)x, (const unsigned short*)w, (const float*)shift, (const float*)scale,
        (const int*)idx, (signed char*)qx, (float*)xs, rows, cols, eps);
    return launch_check("modulate_rotq"); }
int tandem_igpu_gate_modulate_rotq(void* handle, const void* x_prev, const void* gate, const void* other_a, const void* xs_in,
                               const void* other_b, const void* ws, const void* idx, const void* w, const void* shift, const void* scale,
                               void* x_out, void* qx, void* xs_out, int rows, int cols, float eps, int split) {
    if (!handle || !x_prev || !gate || !other_a || !idx || !w || !shift || !scale || !x_out || !qx || !xs_out) return -1;
    if (rows < 0 || cols != 5376) { set_error("gate_modulate_rotq: requires rows >= 0 and cols == 5376 (NG=21)"); return -2; }
    if (split < 0 || split > cols || (split & 7) != 0) { set_error("gate_modulate_rotq: invalid split"); return -2; }
    if (split > 0 && (!other_b || !xs_in || !ws)) return -1;
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    gate_modulate_rotq_kernel<21><<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)x_prev, (const float*)gate, (const unsigned short*)other_a, (const float*)xs_in,
        (const int*)other_b, (const float*)ws, (const int*)idx, (const unsigned short*)w,
        (const float*)shift, (const float*)scale, (unsigned short*)x_out, (signed char*)qx, (float*)xs_out,
        rows, cols, eps, split);
    return launch_check("gate_modulate_rotq"); }
int tandem_igpu_silu_mul_rotq_ld2(void* handle, const void* hidden_a, const void* hidden_b, const void* hidden_c, const void* xs_in,
                              const void* ws, void* qx, void* xs_out, int rows, int half, long long ld_a, long long ld_b,
                              long long ld_c, int split, int split_c, long long q_ld) {
    if (!handle || !hidden_a || !qx || !xs_out) return -1;
    if (rows < 0 || half != 14336) { set_error("silu_mul_rotq: requires rows >= 0 and half == 14336 (NG=56)"); return -2; }
    if ((split > 0 || split_c > 0) && (!hidden_b || !hidden_c || !xs_in || !ws)) return -1;
    if (ld_a <= 0) ld_a = 2LL * half;
    if (ld_b <= 0) ld_b = split;
    if (ld_c <= 0) ld_c = split_c;
    if (q_ld <= 0) q_ld = half;
    if (ld_a < 2LL * half || split < 0 || split_c < 0 || split > half || split_c > half ||
        (split > 0 && ld_b < split) || (split_c > 0 && ld_c < split_c) || q_ld < half) {
        set_error("silu_mul_rotq: invalid split/ld"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    silu_mul_rotq_kernel<56><<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)hidden_a, (const int*)hidden_b, (const int*)hidden_c,
        (const float*)xs_in, (const float*)ws, (signed char*)qx, (float*)xs_out, rows, half, ld_a, ld_b, ld_c, split, split_c, q_ld);
    return launch_check("silu_mul_rotq"); }
int tandem_igpu_silu_mul_rotq_ld(void* handle, const void* hidden_a, const void* hidden_b, const void* xs_in, const void* ws, void* qx, void* xs_out,
                             int rows, int half, long long ld_a, long long ld_b, int split, long long q_ld) {
    return tandem_igpu_silu_mul_rotq_ld2(handle, hidden_a, hidden_b, hidden_a, xs_in, ws, qx, xs_out,
                                     rows, half, ld_a, ld_b, 0, split, 0, q_ld); }
int tandem_igpu_silu_mul_rotq(void* handle, const void* hidden_a, const void* hidden_b, const void* xs_in, const void* ws, void* qx, void* xs_out,
                           int rows, int half, long long ld_a, long long ld_b, int split) {
    return tandem_igpu_silu_mul_rotq_ld(handle, hidden_a, hidden_b, xs_in, ws, qx, xs_out, rows, half, ld_a, ld_b, split, half); }
int tandem_igpu_qk_norm_rope_split(void* handle, void* qkv_a, void* qkv_b, const void* xs, const void* ws, const void* q_norm,
                               const void* k_norm, const void* cos_sin, int rows, int heads, int inner, float eps,
                               int do_rope, long long ld_a, long long ld_b, int split) {
    if (!handle || !qkv_a || !q_norm || !k_norm) return -1;
    if (do_rope && !cos_sin) return -1;
    if (rows < 0 || heads <= 0 || inner != heads * 128) {
        set_error("qk_norm_rope: requires rows >= 0, heads > 0 and inner == heads * 128");
        return -2; }
    if (split > 0 && (!qkv_b || !ws)) return -1;
    if (split > 0 && (split & 127) != 0) { set_error("qk_norm_rope: split must be a multiple of 128 (one head)"); return -2; }
    if (ld_a <= 0) ld_a = 3LL * inner;
    if (ld_b <= 0) ld_b = split;
    if (ld_a < 3LL * inner || (split > 0 && (split > 3 * inner || ld_b < split))) { set_error("qk_norm_rope: invalid split/ld"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    const long long tasks = (long long)rows * heads * 2;
    int blocks = (int)((tasks + 4 * 512 - 1) / (4 * 512));
    if (blocks < 1) blocks = 1;
    if (blocks > 2048) blocks = 2048;
    qk_norm_rope_kernel<<<blocks, 128, 0, ctx->stream>>>(
        (unsigned short*)qkv_a, (const int*)qkv_b, (const float*)xs, (const float*)ws,
        (const unsigned short*)q_norm, (const unsigned short*)k_norm, (const unsigned short*)cos_sin,
        rows, heads, inner, eps, do_rope, ld_a, ld_b, split);
    return launch_check("qk_norm_rope"); }
int tandem_igpu_qk_norm_rope(void* handle, void* qkv, const void* q_norm, const void* k_norm, const void* cos_sin,
                         int rows, int heads, int inner, float eps, int do_rope) {
    return tandem_igpu_qk_norm_rope_split(handle, qkv, nullptr, nullptr, nullptr, q_norm, k_norm, cos_sin, rows, heads, inner, eps, do_rope, 0, 0, 0); }
int tandem_igpu_v_transpose(void* handle, const void* qkv, void* vt, int rows, int heads, int ld, int v_offset) {
    if (!handle || !qkv || !vt) return -1;
    if (rows < 0 || heads <= 0 || ld <= 0 || v_offset < 0 || (ld & 7) != 0) {
        set_error("v_transpose: invalid shape/stride");
        return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    const int ntiles = (rows + A2_KT - 1) / A2_KT;
    v_transpose_kernel<<<dim3((ntiles + 7) / 8, heads, 1), 256, 0, ctx->stream>>>(
        (const unsigned short*)qkv, (unsigned short*)vt, rows, heads, ld, v_offset, ntiles);
    return launch_check("v_transpose"); }
int tandem_igpu_attention_packed(void* handle, const void* qkv, const void* vt, void* out, const void* tile_desc,
                             int num_tiles, int heads, int ld, int out_stride, int k_offset, int v_offset, int vt_tiles) {
    if (!handle || !qkv || !vt || !out || !tile_desc) return -1;
    if (num_tiles < 0 || heads <= 0 || ld <= 0 || out_stride <= 0 || k_offset < 0 || v_offset < 0 || vt_tiles <= 0 ||
        (ld & 7) != 0 || (out_stride & 7) != 0) {
        set_error("attention_packed: invalid shape/stride");
        return -2; }
    if (num_tiles == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    // Barrier diagnostic only (default 0): extra barriers per key tile.
    const char* xb_env = std::getenv("H3_ATTN_XBARRIER");
    const int xbar = xb_env ? std::atoi(xb_env) : 0;
    attention_packed_kernel<<<dim3(num_tiles, heads, 1), A2_WARPS * 32, 0, ctx->stream>>>(
        (const unsigned short*)qkv, (const unsigned short*)vt, (unsigned short*)out,
        (const int*)tile_desc, heads, ld, out_stride, k_offset, v_offset, vt_tiles, xbar);
    return launch_check("attention_packed"); }
int tandem_igpu_bf16_linear(void* handle, const void* a, const void* w, const void* bias, void* out, int m, int n, int k) {
    if (!handle || !a || !w || !out) return -1;
    if (m < 0 || n < 0 || k <= 0 || (k & 7) != 0) { set_error("bf16_linear: requires m,n >= 0 and K a positive multiple of 8"); return -2; }
    if (m == 0 || n == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    bf16_linear_kernel<<<dim3((n + GBN - 1) / GBN, (m + GBM - 1) / GBM, 1), GTHREADS, 0, ctx->stream>>>(
        (const unsigned short*)a, (const unsigned short*)w, (const unsigned short*)bias, (unsigned short*)out, m, n, k);
    return launch_check("bf16_linear"); }
int tandem_igpu_bf16_linear_tw(void* handle, const void* a, const void* wt, const void* bias, void* out, int m, int n, int k) {
    if (!handle || !a || !wt || !out) return -1;
    if (m < 0 || n <= 0 || (n & (GBN - 1)) != 0 || k <= 0 || (k & (GBK - 1)) != 0) {
        set_error("bf16_linear_tw: requires m >= 0, N a positive multiple of 256 and K a positive multiple of 32"); return -2; }
    if (m == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    // 512-row tiles win whenever they still fill the array: the same two
    // barriers per k slice then cover twice the wmma work. Narrow N (VAE out /
    // proj / fc2) would lose occupancy, so it keeps the 256-row kernel.
    // Splitting the M range (whole 512-blocks + a 256-row remainder launch) was
    // also measured: the extra serialised launches cost more than the padding
    // they save.
    const int blocks_big = ((m + GBM_BIG - 1) / GBM_BIG) * (n / GBN);
    if (blocks_big >= 60) {
        bf16_linear_tw_big_kernel<<<dim3(n / GBN, (m + GBM_BIG - 1) / GBM_BIG, 1), GTHREADS_BIG, 0, ctx->stream>>>(
            (const unsigned short*)a, (const unsigned short*)wt, (const unsigned short*)bias, (unsigned short*)out, m, n, k);
        return launch_check("bf16_linear_tw_big"); }
    bf16_linear_tw_kernel<<<dim3(n / GBN, (m + GBM - 1) / GBM, 1), GTHREADS, 0, ctx->stream>>>(
        (const unsigned short*)a, (const unsigned short*)wt, (const unsigned short*)bias, (unsigned short*)out, m, n, k);
    return launch_check("bf16_linear_tw"); }
int tandem_igpu_vae_qkv_rope(void* handle, const void* qkv, const void* cos_t, const void* sin_t, void* q, void* k, void* v,
                         int s, int heads, float eps) {
    if (!handle || !qkv || !cos_t || !sin_t || !q || !k || !v) return -1;
    if (s < 0 || heads <= 0) return -2;
    if (s == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    const long long tasks = (long long)s * heads;
    int blocks = (int)((tasks + 4 * 256 - 1) / (4 * 256));
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;
    vae_qkv_rope_kernel<<<blocks, 128, 0, ctx->stream>>>(
        (const unsigned short*)qkv, (const unsigned short*)cos_t, (const unsigned short*)sin_t,
        (unsigned short*)q, (unsigned short*)k, (unsigned short*)v, s, heads, eps);
    return launch_check("vae_qkv_rope"); }
int tandem_igpu_vae_attention(void* handle, const void* q, const void* k, const void* v, void* out, int s, int heads, int batch) {
    if (!handle || !q || !k || !v || !out) return -1;
    if (s < 0 || heads <= 0 || batch < 0) return -2;
    if (s == 0 || batch == 0) return 0;
    if (s > 264) { set_error("vae_attention: s > 264 not supported"); return -2; }
    auto* ctx = static_cast<IgpuCtx*>(handle);
    vae_attention_wmma_kernel<<<dim3((s + 63) / 64, heads, batch), 128, 0, ctx->stream>>>(
        (const unsigned short*)q, (const unsigned short*)k, (const unsigned short*)v, (unsigned short*)out, s, heads, batch);
    return launch_check("vae_attention"); }
int tandem_igpu_scale_residual(void* handle, const void* x, const void* o, const void* scale, void* out, int rows, int cols) {
    if (!handle || !x || !o || !scale || !out) return -1;
    if (rows < 0 || cols <= 0 || (cols & 7) != 0) { set_error("scale_residual: requires rows >= 0 and cols a positive multiple of 8"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    const long long total = (long long)rows * cols;
    scale_residual_kernel<<<(int)((total / 8 + 255) / 256), 256, 0, ctx->stream>>>(
        (const unsigned short*)x, (const unsigned short*)o, (const unsigned short*)scale, (unsigned short*)out, rows, cols);
    return launch_check("scale_residual"); }
int tandem_igpu_layernorm(void* handle, const void* x, const void* w, const void* b, void* out, int rows, int cols, float eps) {
    if (!handle || !x || !w || !b || !out) return -1;
    if (rows < 0 || cols <= 0) return -2;
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    layernorm_kernel<<<rows, 256, 0, ctx->stream>>>(
        (const unsigned short*)x, (const unsigned short*)w, (const unsigned short*)b, (unsigned short*)out, rows, cols, eps);
    return launch_check("layernorm"); }
int tandem_igpu_f32_linear(void* handle, const void* a, int a_bf16, const void* w, int w_bf16, const void* bias, void* out,
                       int out_bf16, int m, int n, int k) {
    if (!handle || !a || !w || !out) return -1;
    if (m < 0 || n < 0 || k < 0) return -2;
    if (m == 0 || n == 0 || k == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    dim3 grid((n + 63) / 64, (m + 63) / 64, 1);
    const int mode = (a_bf16 ? 4 : 0) | (w_bf16 ? 2 : 0) | (out_bf16 ? 1 : 0);
    const float* bp = static_cast<const float*>(bias);
    switch (mode) {
        case 0: f32_linear_kernel<false, false, false><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        case 1: f32_linear_kernel<false, false, true><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        case 2: f32_linear_kernel<false, true, false><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        case 3: f32_linear_kernel<false, true, true><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        case 4: f32_linear_kernel<true, false, false><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        case 5: f32_linear_kernel<true, false, true><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        case 6: f32_linear_kernel<true, true, false><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break;
        default: f32_linear_kernel<true, true, true><<<grid, 256, 0, ctx->stream>>>(a, w, bp, out, m, n, k); break; }
    return launch_check("f32_linear"); }
int tandem_igpu_add_bf16(void* handle, const void* a, const void* b, void* out, long long n) {
    if (!handle || !a || !b || !out) return -1;
    if (n < 0) return -2;
    if (n == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    add_bf16_kernel<<<(int)(((n + 7) / 8 + 255) / 256), 256, 0, ctx->stream>>>(
        (const unsigned short*)a, (const unsigned short*)b, (unsigned short*)out, n);
    return launch_check("add_bf16"); }
int tandem_igpu_adaln_all(void* handle, const void* in, const void* w, const void* b, void* out, int n_blocks) {
    if (!handle || !in || !w || !out) return -1;
    if (n_blocks < 0) return -2;
    if (n_blocks == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    const long long total = (long long)n_blocks * 96768;
    adaln_all_kernel<<<(int)((total + 255) / 256), 256, 0, ctx->stream>>>(
        (const float*)in, (const float*)w, (const float*)b, (float*)out, n_blocks);
    return launch_check("adaln_all"); }
static int te_blocks(long long tasks) {
    long long b = (tasks + 8 * 128 - 1) / (8 * 128);
    if (b < 1) b = 1;
    if (b > 2048) b = 2048;
    return (int)b; }
int tandem_igpu_te_qk_norm_rope(void* handle, void* q, void* k, const void* q_norm, const void* k_norm,
                            const void* cos_t, const void* sin_t, int rows, int heads, int kv_heads, float eps) {
    if (!handle || !q || !k || !q_norm || !k_norm || !cos_t || !sin_t) return -1;
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0) { set_error("te_qk_norm_rope: bad shape"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    te_qk_norm_rope_kernel<<<te_blocks((long long)rows * (heads + kv_heads)), 256, 0, ctx->stream>>>(
        (unsigned short*)q, (unsigned short*)k, (const unsigned short*)q_norm, (const unsigned short*)k_norm,
        (const unsigned short*)cos_t, (const unsigned short*)sin_t, rows, heads, kv_heads, eps);
    return launch_check("te_qk_norm_rope"); }
int tandem_igpu_te_attention_causal_gqa(void* handle, const void* q, const void* k, const void* v, void* out,
                                    int rows, int heads, int kv_heads) {
    if (!handle || !q || !k || !v || !out) return -1;
    if (rows < 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0) { set_error("te_attention: bad shape"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    te_attention_causal_gqa_kernel<<<te_blocks((long long)rows * heads), 256, 0, ctx->stream>>>(
        (const unsigned short*)q, (const unsigned short*)k, (const unsigned short*)v, (unsigned short*)out, rows, heads, kv_heads);
    return launch_check("te_attention"); }
int tandem_igpu_te_swiglu(void* handle, const void* gate, const void* up, void* out, int rows, int cols) {
    if (!handle || !gate || !up || !out) return -1;
    if (rows < 0 || cols <= 0 || (cols & 7) != 0) { set_error("te_swiglu: requires rows >= 0 and cols a positive multiple of 8"); return -2; }
    if (rows == 0) return 0;
    auto* ctx = static_cast<IgpuCtx*>(handle);
    te_swiglu_kernel<<<rows, 256, 0, ctx->stream>>>((const unsigned short*)gate, (const unsigned short*)up, (unsigned short*)out, rows, cols);
    return launch_check("te_swiglu"); }
}  // extern "C"
