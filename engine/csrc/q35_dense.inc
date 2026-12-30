// Dense W8A8 kernels (D1 fused M=1 GEMV, P2 fused-epilogue WMMA GEMM),
// bf16 WMMA GEMM (router), lm_head argmax, embedding and GemmaRMSNorm helpers.

// ---------------- D1: fused quant + int8 GEMV (M=1) ----------------
__global__ void __launch_bounds__(256)
q35_gemv_m1_kernel(const u16* __restrict__ x, const signed char* __restrict__ W,
                   const float* __restrict__ ws, u16* __restrict__ out, int N, int K) {
    __shared__ signed char sx[4096];
    __shared__ float sh[8];
    __shared__ float s_scale;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float amax = 0.0f;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float v[8];
        ld8_bf16_a8(x + k0, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = block_reduce_max(amax, sh);
    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 127.0f);
    const float inv = 1.0f / scale;
    if (tid == 0) s_scale = scale;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float v[8];
        ld8_bf16_a8(x + k0, v);
        signed char q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f = fminf(fmaxf(round_away(v[i] * inv), -127.0f), 127.0f);
            q[i] = (signed char)f;
        }
        *reinterpret_cast<int2*>(sx + k0) = *reinterpret_cast<const int2*>(q);
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    int acc = 0;
    const signed char* wr = W + (long long)row * K;
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
        const int2 wv = *reinterpret_cast<const int2*>(wr + k0);
        const int2 xv = *reinterpret_cast<const int2*>(sx + k0);
        acc += dot_i8x8(wv, xv);
    }
    acc = warp_reduce_sum_i(acc);
    if (lane == 0) out[row] = f2bf((float)acc * s_scale * ws[row]);
}

// ---------------- decode router: bf16 GEMV for 256 experts + shared gate in one launch ----------------
__global__ void __launch_bounds__(256)
q35_router_decode_kernel(const u16* __restrict__ xn, const u16* __restrict__ router_w,
                         const u16* __restrict__ shared_gate_w, u16* __restrict__ logits,
                         u16* __restrict__ sgate, int K) {
    __shared__ float sx[2048];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float v[8];
        ld8_bf16_a8(xn + k0, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sx[k0 + i] = v[i];
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    if (row >= 257) return;
    const u16* wr = (row < 256) ? (router_w + (long long)row * K) : shared_gate_w;
    float acc = 0.0f;
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
        float wv[8];
        ld8_bf16_a8(wr + k0, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc += wv[i] * sx[k0 + i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (row < 256) logits[row] = f2bf(acc);
        else sgate[0] = f2bf(acc);
    }
}

// Router decode with 4-way K split per row (2 rows x 4 warps per block, grid ceil(257/2)).
__global__ void __launch_bounds__(256)
q35_router_decode_v2(const u16* __restrict__ xn, const u16* __restrict__ router_w,
                     const u16* __restrict__ shared_gate_w, u16* __restrict__ logits,
                     u16* __restrict__ sgate, int K) {
    __shared__ float sx[2048];
    __shared__ float red[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 2 + (warp >> 2);
    const int sub = warp & 3;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float v[8];
        ld8_bf16_a8(xn + k0, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sx[k0 + i] = v[i];
    }
    __syncthreads();
    float acc = 0.0f;
    if (row < 257) {
        const u16* wr = (row < 256) ? (router_w + (long long)row * K) : shared_gate_w;
        const int kbase = sub * (K / 4);
        const int kend = kbase + K / 4;
        for (int k0 = kbase + lane * 8; k0 < kend; k0 += 256) {
            float wv[8];
            ld8_bf16_a8(wr + k0, wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += wv[i] * sx[k0 + i];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (sub == 0 && lane == 0 && row < 257) {
        const int base = (warp >> 2) * 4;
        const float total = red[base] + red[base + 1] + red[base + 2] + red[base + 3];
        if (row < 256) logits[row] = f2bf(total);
        else sgate[0] = f2bf(total);
    }
}

// Col-parallel (4 warps per row) int8 GEMV for small-N shared-expert gate/up (K=2048).
__global__ void __launch_bounds__(256)
q35_gemv_i8_col4_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                        const signed char* __restrict__ W, const float* __restrict__ ws,
                        u16* __restrict__ out, int N, int K) {
    __shared__ signed char sx[2048];
    __shared__ int red[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 2 + (warp >> 2);
    const int sub = warp & 3;
    for (int c = tid; c < K / 8; c += 256)
        *reinterpret_cast<int2*>(sx + c * 8) = *reinterpret_cast<const int2*>(xq + c * 8);
    __syncthreads();
    int acc = 0;
    if (row < N) {
        const signed char* wr = W + (long long)row * K;
        const int kbase = sub * (K / 4);
        const int kend = kbase + K / 4;
        for (int k0 = kbase + lane * 8; k0 < kend; k0 += 256) {
            const int2 w0 = *reinterpret_cast<const int2*>(wr + k0);
            const int2 s0 = *reinterpret_cast<const int2*>(sx + k0);
            acc += dot_i8x8(w0, s0);
        }
    }
    acc = warp_reduce_sum_i(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (sub == 0 && lane == 0 && row < N) {
        const int base = (warp >> 2) * 4;
        const int total = red[base] + red[base + 1] + red[base + 2] + red[base + 3];
        out[row] = f2bf((float)total * xs[0] * ws[row]);
    }
}

// ---------------- D1 v2: prequantized int8 GEMV (xq/xs produced once and shared) ----------------
static __device__ __forceinline__ int q_dot_i8x16(const int4& w, const int4& x) {
    const int2 w0 = make_int2(w.x, w.y), w1 = make_int2(w.z, w.w);
    const int2 x0 = make_int2(x.x, x.y), x1 = make_int2(x.z, x.w);
    return dot_i8x8(w0, x0) + dot_i8x8(w1, x1);
}

// Vectorized int4 (16B/lane) GEMV; keeps warp chunk rotation to spread L2/bank traffic.
__global__ void __launch_bounds__(256)
q35_gemv_i8_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                   const signed char* __restrict__ W, const float* __restrict__ ws,
                   u16* __restrict__ out, int N, int K) {
    __shared__ signed char sx[4096];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int c = tid * 16; c < K; c += 256 * 16)
        *reinterpret_cast<int4*>(sx + c) = *reinterpret_cast<const int4*>(xq + c);
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const signed char* wr = W + (long long)row * K;
    int acc = 0;
    const int cs = K / 512;
    #pragma unroll 4
    for (int it = 0; it < cs; ++it) {
        const int c = (it + warp) % cs;
        const int k0 = c * 512 + lane * 16;
        const int4 w0 = *reinterpret_cast<const int4*>(wr + k0);
        const int4 s0 = *reinterpret_cast<const int4*>(sx + k0);
        acc += q_dot_i8x16(w0, s0);
    }
    acc = warp_reduce_sum_i(acc);
    if (lane == 0) out[row] = f2bf((float)acc * xs[0] * ws[row]);
}


// Multi-row int8 GEMV (M=2..8): reads each weight row once and accumulates M
// token rows (same grid/parallelism as M=1 GEMV: N/8 blocks x 8 warps).
// Requires K%512==0, K<=4096, M*K <= 32768 (dynamic shared holds quantized x).
template <int MM>
__global__ void __launch_bounds__(256)
q35_gemv_i8_multi_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                         const signed char* __restrict__ W, const float* __restrict__ ws,
                         u16* __restrict__ out, int N, int K, int out_stride) {
    extern __shared__ signed char sxm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < MM; ++m) {
        const signed char* src = xq + (long long)m * K;
        signed char* dst = sxm + (long long)m * K;
        for (int c = tid * 16; c < K; c += 256 * 16)
            *reinterpret_cast<int4*>(dst + c) = *reinterpret_cast<const int4*>(src + c);
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const signed char* wr = W + (long long)row * K;
    int acc[MM];
    #pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0;
    const int cs = K / 512;
    for (int it0 = 0; it0 < cs; it0 += 4) {
        int4 wb[4];
        int cnt = cs - it0;
        if (cnt > 4) cnt = 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < cnt) {
                const int c = (it0 + j + warp) % cs;
                wb[j] = *reinterpret_cast<const int4*>(wr + c * 512 + lane * 16);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < cnt) {
                const int c = (it0 + j + warp) % cs;
                const int k0 = c * 512 + lane * 16;
                #pragma unroll
                for (int m = 0; m < MM; ++m) {
                    const int4 s0 = *reinterpret_cast<const int4*>(sxm + (long long)m * K + k0);
                    acc[m] += q_dot_i8x16(wb[j], s0);
                }
            }
        }
    }
    const float wscale = ws[row];
    #pragma unroll
    for (int m = 0; m < MM; ++m) {
        int a = warp_reduce_sum_i(acc[m]);
        if (lane == 0) out[(long long)m * out_stride + row] = f2bf((float)a * xs[m] * wscale);
    }
}

// Generic scalar fallback for GEMV shapes outside the vectorized int4 constraints.
__global__ void __launch_bounds__(256)
q35_gemv_i8_generic_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                           const signed char* __restrict__ W, const float* __restrict__ ws,
                           u16* __restrict__ out, int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const signed char* wr = W + (long long)row * K;
    int acc = 0;
    for (int k = lane; k < K; k += 32)
        acc += (int)wr[k] * (int)xq[k];
    acc = warp_reduce_sum_i(acc);
    if (lane == 0) out[row] = f2bf((float)acc * xs[0] * ws[row]);
}

// ---------------- quantize rows (prefill GEMM input) ----------------
__global__ void __launch_bounds__(256)
q35_quant_rows_kernel(const u16* __restrict__ x, signed char* __restrict__ qx, float* __restrict__ xs,
                      int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* xr = x + (long long)row * K;
    signed char* qr = qx + (long long)row * K;
    float amax = 0.0f;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float v[8];
        ld8_bf16_a8(xr + k0, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = block_reduce_max(amax, sh);
    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 127.0f);
    const float inv = 1.0f / scale;
    if (tid == 0) xs[row] = scale;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float v[8];
        ld8_bf16_a8(xr + k0, v);
        signed char q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f = fminf(fmaxf(round_away(v[i] * inv), -127.0f), 127.0f);
            q[i] = (signed char)f;
        }
        *reinterpret_cast<int2*>(qr + k0) = *reinterpret_cast<const int2*>(q);
    }
}

// ---------------- P2: WMMA int8 GEMM + fused scale epilogue ----------------
using QFragA = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, int8_t, rocwmma::row_major>;
using QFragB = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, int8_t, rocwmma::col_major>;
using QFragAcc = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, int32_t>;
template <typename FragT>
__device__ __forceinline__ void qfill_i8(FragT& f, const int2& raw) { auto& st = *f; st[0] = raw.x; st[1] = raw.y; }
__device__ __forceinline__ void qstore_lds_i8(signed char* dst, const int4& v) {
    int2* p = reinterpret_cast<int2*>(dst);
    p[0] = make_int2(v.x, v.y);
    p[1] = make_int2(v.z, v.w);
}
constexpr int Q_BM = 128, Q_BN = 256, Q_BK = 128, Q_PAD = 8, Q_LDS = Q_BK + Q_PAD;
constexpr int Q_WM = 4, Q_WN = 4, Q_WARPS = Q_WM * Q_WN, Q_THREADS = Q_WARPS * 32;
constexpr int Q_SEGS = Q_BK / 16, Q_LI = (Q_BM + Q_BN) * Q_SEGS / Q_THREADS;
constexpr int Q_WMF = Q_BM / (Q_WM * 16), Q_WNF = Q_BN / (Q_WN * 16);

__global__ void __launch_bounds__(Q_THREADS)
q35_gemm_i8_kernel(const signed char* __restrict__ A, const signed char* __restrict__ W,
                   const float* __restrict__ xs, const float* __restrict__ ws,
                   u16* __restrict__ out, int M, int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / Q_WN, warp_n = warp % Q_WN;
    const int m0 = blockIdx.y * Q_BM, n0 = blockIdx.x * Q_BN;
    __shared__ __align__(16) signed char sAB[(Q_BM + Q_BN) * Q_LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + Q_BM * Q_LDS;
    QFragAcc acc[Q_WMF][Q_WNF];
    #pragma unroll
    for (int i = 0; i < Q_WMF; ++i)
        #pragma unroll
        for (int j = 0; j < Q_WNF; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    int a_rows = M - m0, b_rows = N - n0;
    if (a_rows > Q_BM) a_rows = Q_BM;
    if (a_rows < 0) a_rows = 0;
    if (b_rows > Q_BN) b_rows = Q_BN;
    if (b_rows < 0) b_rows = 0;
    const int nk = K / Q_BK;
    const signed char* a_base = A + (long long)m0 * K;
    const signed char* w_base = W + (long long)n0 * K;
    const int lds_seg = tid % Q_SEGS, lds_row0 = tid / Q_SEGS;
    int4 ra[Q_LI], rb[Q_LI];
    auto load_tile = [&](int kt) {
        const int k0 = kt * Q_BK + lds_seg * 16;
        #pragma unroll
        for (int it = 0; it < Q_LI; ++it) {
            const int r = lds_row0 + it * (Q_THREADS / Q_SEGS);
            ra[it] = (r < a_rows) ? *reinterpret_cast<const int4*>(a_base + (long long)r * K + k0)
                                  : make_int4(0, 0, 0, 0);
            rb[it] = (r >= Q_BM && r - Q_BM < b_rows)
                         ? ld16_i8_a8(w_base + (long long)(r - Q_BM) * K + k0)
                         : make_int4(0, 0, 0, 0);
        }
    };
    auto store_tile = [&]() {
        #pragma unroll
        for (int it = 0; it < Q_LI; ++it) {
            const int r = lds_row0 + it * (Q_THREADS / Q_SEGS);
            if (r < Q_BM) qstore_lds_i8(&sA[r * Q_LDS + lds_seg * 16], ra[it]);
            else qstore_lds_i8(&sB[(r - Q_BM) * Q_LDS + lds_seg * 16], rb[it]);
        }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < Q_SEGS; ++ks) {
            QFragA fa[Q_WMF];
            QFragB fb[Q_WNF];
            #pragma unroll
            for (int i = 0; i < Q_WMF; ++i) {
                const int row = warp_m * (16 * Q_WMF) + i * 16 + (lane & 15);
                qfill_i8(fa[i], *reinterpret_cast<const int2*>(sA + row * Q_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int j = 0; j < Q_WNF; ++j) {
                const int row = warp_n * (16 * Q_WNF) + j * 16 + (lane & 15);
                qfill_i8(fb[j], *reinterpret_cast<const int2*>(sB + row * Q_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int i = 0; i < Q_WMF; ++i)
                #pragma unroll
                for (int j = 0; j < Q_WNF; ++j) rocwmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
    }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    #pragma unroll
    for (int i = 0; i < Q_WMF; ++i) {
        const int frag_m = m0 + warp_m * (16 * Q_WMF) + i * 16;
        #pragma unroll
        for (int j = 0; j < Q_WNF; ++j) {
            const int frag_n = n0 + warp_n * (16 * Q_WNF) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8, gm = frag_m + r, gn = frag_n + c;
            if (gm < M && gn + 7 < N) {
                const float x = xs[gm];
                float vals[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) vals[e] = (float)scratch[r * 16 + c + e] * x * ws[gn + e];
                u16 packed[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) packed[e] = f2bf(vals[e]);
                *reinterpret_cast<int4*>(out + (long long)gm * N + gn) = *reinterpret_cast<const int4*>(packed);
            } else if (gm < M) {
                for (int e = 0; e < 8; ++e) {
                    const int n = gn + e;
                    if (n < N) out[(long long)gm * N + n] = f2bf((float)scratch[r * 16 + c + e] * xs[gm] * ws[n]);
                }
            }
            __syncwarp();
        }
    }
}

// ---------------- packed blocked-layout WMMA int8 GEMM (prefill, wp non-null) ----------------
// B layout: [N/BN][K/BK][BN][BK] contiguous; grid: x = M tiles, y = N tiles.
__global__ void __launch_bounds__(Q_THREADS)
q35_gemm_i8_packed_kernel(const signed char* __restrict__ A, const signed char* __restrict__ Wp,
                          const float* __restrict__ xs, const float* __restrict__ ws,
                          u16* __restrict__ out, int M, int N, int K, int out_stride) {
    constexpr int A_LI = Q_BM * Q_SEGS / Q_THREADS;  // 2
    constexpr int B_LI = Q_BN * Q_SEGS / Q_THREADS;  // 4
    constexpr int A_ROWS_PER_IT = Q_THREADS / Q_SEGS;  // 64
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / Q_WN, warp_n = warp % Q_WN;
    const int m0 = blockIdx.x * Q_BM, n0 = blockIdx.y * Q_BN;
    __shared__ __align__(16) signed char sAB[(Q_BM + Q_BN) * Q_LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + Q_BM * Q_LDS;
    QFragAcc acc[Q_WMF][Q_WNF];
    #pragma unroll
    for (int i = 0; i < Q_WMF; ++i)
        #pragma unroll
        for (int j = 0; j < Q_WNF; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    int a_rows = M - m0;
    if (a_rows > Q_BM) a_rows = Q_BM;
    if (a_rows < 0) a_rows = 0;
    const int nk = K / Q_BK;
    const signed char* a_base = A + (long long)m0 * K;
    const signed char* w_tile0 = Wp + (long long)(n0 / Q_BN) * nk * Q_BN * Q_BK;
    const int a_seg = tid % Q_SEGS, a_row0 = tid / Q_SEGS;
    int4 ra[A_LI], rb[B_LI];
    auto load_tile = [&](int kt) {
        const int k0 = kt * Q_BK + a_seg * 16;
        #pragma unroll
        for (int it = 0; it < A_LI; ++it) {
            const int r = a_row0 + it * A_ROWS_PER_IT;
            ra[it] = (r < a_rows) ? *reinterpret_cast<const int4*>(a_base + (long long)r * K + k0)
                                  : make_int4(0, 0, 0, 0);
        }
        const int4* bt = reinterpret_cast<const int4*>(w_tile0 + (long long)kt * Q_BN * Q_BK);
        #pragma unroll
        for (int it = 0; it < B_LI; ++it) rb[it] = bt[tid + it * Q_THREADS];
    };
    auto store_tile = [&]() {
        #pragma unroll
        for (int it = 0; it < A_LI; ++it) {
            const int r = a_row0 + it * A_ROWS_PER_IT;
            if (r < Q_BM) qstore_lds_i8(&sA[r * Q_LDS + a_seg * 16], ra[it]);
        }
        #pragma unroll
        for (int it = 0; it < B_LI; ++it) {
            const int idx = tid + it * Q_THREADS;
            const int r = idx / Q_SEGS, seg = idx % Q_SEGS;
            qstore_lds_i8(&sB[r * Q_LDS + seg * 16], rb[it]);
        }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < Q_SEGS; ++ks) {
            QFragA fa[Q_WMF];
            QFragB fb[Q_WNF];
            #pragma unroll
            for (int i = 0; i < Q_WMF; ++i) {
                const int row = warp_m * (16 * Q_WMF) + i * 16 + (lane & 15);
                qfill_i8(fa[i], *reinterpret_cast<const int2*>(sA + row * Q_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int j = 0; j < Q_WNF; ++j) {
                const int row = warp_n * (16 * Q_WNF) + j * 16 + (lane & 15);
                qfill_i8(fb[j], *reinterpret_cast<const int2*>(sB + row * Q_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int i = 0; i < Q_WMF; ++i)
                #pragma unroll
                for (int j = 0; j < Q_WNF; ++j) rocwmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
    }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    #pragma unroll
    for (int i = 0; i < Q_WMF; ++i) {
        const int frag_m = m0 + warp_m * (16 * Q_WMF) + i * 16;
        #pragma unroll
        for (int j = 0; j < Q_WNF; ++j) {
            const int frag_n = n0 + warp_n * (16 * Q_WNF) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8, gm = frag_m + r, gn = frag_n + c;
            if (gm < M && gn + 7 < N) {
                const float x = xs[gm];
                float vals[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) vals[e] = (float)scratch[r * 16 + c + e] * x * ws[gn + e];
                u16 packed[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) packed[e] = f2bf(vals[e]);
                *reinterpret_cast<int4*>(out + (long long)gm * out_stride + gn) = *reinterpret_cast<const int4*>(packed);
            } else if (gm < M) {
                for (int e = 0; e < 8; ++e) {
                    const int n = gn + e;
                    if (n < N) out[(long long)gm * out_stride + n] = f2bf((float)scratch[r * 16 + c + e] * xs[gm] * ws[n]);
                }
            }
            __syncwarp();
        }
    }
}

// ---------------- small-M packed int8 WMMA GEMM (B<=32 batched decode / verify) ----------------
// Tile: BM=16, BN=128 (half of packed BN256 supertile), BK=128, 256 threads / 8 warps.
// Each warp owns one 16x16 output fragment; shared ~19.6KB allows 2 CTA/SM only if resources fit.
__global__ void __launch_bounds__(256)
q35_gemm_i8_packed_smallm_kernel(const signed char* __restrict__ A, const signed char* __restrict__ Wp,
                                 const float* __restrict__ xs, const float* __restrict__ ws,
                                 u16* __restrict__ out, int M, int N, int K, int out_stride) {
    constexpr int BM = 16, BN = 128, BK = 128, LDS = 136, SEGS = 8;
    constexpr int THREADS = 256, NW = THREADS / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int sup = n0 / 256, sub = (n0 / 128) & 1;
    __shared__ __align__(16) signed char sAB[(BM + BN) * LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + BM * LDS;
    QFragAcc acc;
    rocwmma::fill_fragment(acc, 0);
    int a_rows = M - m0;
    if (a_rows > BM) a_rows = BM;
    if (a_rows < 0) a_rows = 0;
    const int nk = K / BK;
    const signed char* a_base = A + (long long)m0 * K;
    const signed char* w_base = Wp + (long long)sup * nk * (256 * BK) + (long long)sub * (BN * BK);
    const int a_seg = tid & 7, a_row = tid >> 3;
    int4 ra, rb[4];
    auto load_tile = [&](int kt) {
        const int k0 = kt * BK + a_seg * 16;
        if (a_row < BM) {
            ra = (a_row < a_rows) ? *reinterpret_cast<const int4*>(a_base + (long long)a_row * K + k0)
                                  : make_int4(0, 0, 0, 0);
        }
        const int4* bt = reinterpret_cast<const int4*>(w_base + (long long)kt * (256 * BK));
        #pragma unroll
        for (int it = 0; it < 4; ++it) rb[it] = bt[tid + it * THREADS];
    };
    auto store_tile = [&]() {
        if (a_row < BM) qstore_lds_i8(&sA[a_row * LDS + a_seg * 16], ra);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * THREADS;
            const int r = idx / SEGS, seg = idx % SEGS;
            qstore_lds_i8(&sB[r * LDS + seg * 16], rb[it]);
        }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < SEGS; ++ks) {
            QFragA fa;
            QFragB fb;
            const int arow = lane & 15;
            const int brow = warp * 16 + (lane & 15);
            qfill_i8(fa, *reinterpret_cast<const int2*>(sA + arow * LDS + ks * 16 + (lane >> 4) * 8));
            qfill_i8(fb, *reinterpret_cast<const int2*>(sB + brow * LDS + ks * 16 + (lane >> 4) * 8));
            rocwmma::mma_sync(acc, fa, fb, acc);
        }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
    }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    rocwmma::store_matrix_sync(scratch, acc, 16, rocwmma::mem_row_major);
    __syncwarp();
    const int r = lane >> 1, c = (lane & 1) * 8;
    const int gm = m0 + r, gn = n0 + warp * 16 + c;
    if (gm < M && gn + 7 < N) {
        const float x = xs[gm];
        float vals[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) vals[e] = (float)scratch[r * 16 + c + e] * x * ws[gn + e];
        u16 packed[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) packed[e] = f2bf(vals[e]);
        *reinterpret_cast<int4*>(out + (long long)gm * out_stride + gn) = *reinterpret_cast<const int4*>(packed);
    } else if (gm < M) {
        for (int e = 0; e < 8; ++e) {
            const int n = gn + e;
            if (n < N) out[(long long)gm * out_stride + n] = f2bf((float)scratch[r * 16 + c + e] * xs[gm] * ws[n]);
        }
    }
}

// ---------------- bf16 WMMA GEMM (router / small bf16 linears) ----------------
typedef __bf16 v16bf_q __attribute__((ext_vector_type(16)));
typedef float v8f_q __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16bf_q q_load_frag_bf16(const u16* p) { return *reinterpret_cast<const v16bf_q*>(p); }
__device__ __forceinline__ v8f_q q_wmma_bf16(v16bf_q a, v16bf_q b, v8f_q c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ v8f_q q_v8f_zero() { v8f_q z = {0, 0, 0, 0, 0, 0, 0, 0}; return z; }
constexpr int QB_BM = 256, QB_BN = 256, QB_BK = 32, QB_THREADS = 512, QB_LDA = 40;
__global__ void __launch_bounds__(QB_THREADS, 1)
q35_bf16_gemm_kernel(const u16* __restrict__ A, const u16* __restrict__ W, u16* __restrict__ out,
                     int M, int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1, p = lane >> 4, n16 = lane & 15;
    const int m0 = blockIdx.y * QB_BM, n0 = blockIdx.x * QB_BN;
    __shared__ __align__(32) u16 sA[QB_BM * QB_LDA], sB[QB_BN * QB_LDA];
    v8f_q acc[2][8];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = q_v8f_zero();
    int4 va[2], vw[2];
    auto store = [&]() {
        const int row = tid >> 2, seg = tid & 3;
        *reinterpret_cast<int4*>(&sA[row * QB_LDA + seg * 8]) = va[0];
        *reinterpret_cast<int4*>(&sA[(row + 128) * QB_LDA + seg * 8]) = va[1];
        *reinterpret_cast<int4*>(&sB[row * QB_LDA + seg * 8]) = vw[0];
        *reinterpret_cast<int4*>(&sB[(row + 128) * QB_LDA + seg * 8]) = vw[1];
    };
    auto body = [&]() {
        #pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            v16bf_q fa0 = q_load_frag_bf16(&sA[(warp_m * 32 + n16) * QB_LDA + ks * 16]);
            v16bf_q fa1 = q_load_frag_bf16(&sA[(warp_m * 32 + 16 + n16) * QB_LDA + ks * 16]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v16bf_q fb = q_load_frag_bf16(&sB[(warp_n * 128 + j * 16 + n16) * QB_LDA + ks * 16]);
                acc[0][j] = q_wmma_bf16(fa0, fb, acc[0][j]);
                acc[1][j] = q_wmma_bf16(fa1, fb, acc[1][j]);
            }
        }
    };
    const int nk = (K + QB_BK - 1) / QB_BK;
    auto fetch_gen = [&](int kt) {
        const int k0 = kt * QB_BK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * QB_THREADS, row = idx >> 2, seg = idx & 3, koff = k0 + seg * 8;
            va[it] = make_int4(0, 0, 0, 0);
            vw[it] = make_int4(0, 0, 0, 0);
            if (koff < K) {
                if (m0 + row < M) {
                    const u16* ap = A + (long long)(m0 + row) * K + koff;
                    const int2 lo = *reinterpret_cast<const int2*>(ap), hi = *reinterpret_cast<const int2*>(ap + 4);
                    va[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
                }
                if (n0 + row < N) {
                    const u16* wp = W + (long long)(n0 + row) * K + koff;
                    const int2 lo = *reinterpret_cast<const int2*>(wp), hi = *reinterpret_cast<const int2*>(wp + 4);
                    vw[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
                }
            }
        }
    };
    fetch_gen(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch_gen(kt + 1);
        body();
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = n0 + warp_n * 128 + j * 16 + n16;
        if (col >= N) continue;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row0 = m0 + warp_m * 32 + i * 16 + p;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = row0 + 2 * e;
                if (r < M) out[(long long)r * N + col] = f2bf(acc[i][j][e]);
            }
        }
    }
}

// Router multi-M bf16 GEMV (M=2..16, N=256): grid ceil(N/8) blocks, 8 warps
// (one output row per warp); x staged per K-tile (KT=256) in shared, each
// weight vector read once and dotted against all M rows.
__global__ void __launch_bounds__(256)
q35_router_bf16_multi_kernel(const u16* __restrict__ A, const u16* __restrict__ W,
                             u16* __restrict__ out, int M, int N, int K) {
    constexpr int KT = 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    __shared__ __align__(16) u16 sA[16 * KT];
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    const int nk = (K + KT - 1) / KT;
    for (int kt = 0; kt < nk; ++kt) {
        const int nchunks = M * (KT / 8);
        for (int idx = tid; idx < nchunks; idx += 256) {
            const int m = idx / (KT / 8);
            const int c = (idx % (KT / 8)) * 8;
            int4 v = make_int4(0, 0, 0, 0);
            if (kt * KT + c < K)
                v = *reinterpret_cast<const int4*>(A + (long long)m * K + kt * KT + c);
            *reinterpret_cast<int4*>(&sA[m * KT + c]) = v;
        }
        __syncthreads();
        const int kg = kt * KT + lane * 8;
        if (row < N && kg < K) {
            float wv[8];
            ld8_bf16_a8(W + (long long)row * K + kg, wv);
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m < M) {
                    float av[8];
                    ld8_bf16_a8(&sA[m * KT + lane * 8], av);
                    float s = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) s += wv[i] * av[i];
                    acc[m] += s;
                }
            }
        }
        __syncthreads();
    }
    if (row < N) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < M) {
                float s = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off);
                if (lane == 0) out[(long long)m * N + row] = f2bf(s);
            }
        }
    }
}

// Router small-M variant: BM=16, BN=128, BK=64, 8 warps each own one N fragment.
__global__ void __launch_bounds__(256)
q35_router_bf16_wmma_m16_kernel(const u16* __restrict__ A, const u16* __restrict__ W,
                                u16* __restrict__ out, int M, int N, int K) {
    constexpr int RBM = 16, RBN = 128, RBK = 64, RTH = 256, RLDA = 80;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p = lane >> 4, n16 = lane & 15;
    const int m0 = 0, n0 = blockIdx.x * RBN;
    __shared__ __align__(32) u16 sA[RBM * RLDA], sB[RBN * RLDA];
    v8f_q acc;
    acc = q_v8f_zero();
    int4 va[2], vw[4];
    auto fetch = [&](int kt) {
        const int k0 = kt * RBK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * RTH, arow = idx >> 3, aseg = idx & 7, ak = k0 + aseg * 8;
            va[it] = make_int4(0, 0, 0, 0);
            if (ak < K && arow < RBM && arow < M) {
                const u16* ap = A + (long long)arow * K + ak;
                const int2 lo = *reinterpret_cast<const int2*>(ap), hi = *reinterpret_cast<const int2*>(ap + 4);
                va[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * RTH, brow = idx >> 3, bseg = idx & 7, bk = k0 + bseg * 8;
            vw[it] = make_int4(0, 0, 0, 0);
            if (bk < K && n0 + brow < N) {
                const u16* wp = W + (long long)(n0 + brow) * K + bk;
                const int2 lo = *reinterpret_cast<const int2*>(wp), hi = *reinterpret_cast<const int2*>(wp + 4);
                vw[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * RTH, arow = idx >> 3, aseg = idx & 7;
            if (arow < RBM) *reinterpret_cast<int4*>(&sA[arow * RLDA + aseg * 8]) = va[it];
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * RTH, brow = idx >> 3, bseg = idx & 7;
            *reinterpret_cast<int4*>(&sB[brow * RLDA + bseg * 8]) = vw[it];
        }
    };
    const int nk = (K + RBK - 1) / RBK;
    fetch(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch(kt + 1);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            v16bf_q fa = q_load_frag_bf16(&sA[n16 * RLDA + ks * 16]);
            v16bf_q fb = q_load_frag_bf16(&sB[(warp * 16 + n16) * RLDA + ks * 16]);
            acc = q_wmma_bf16(fa, fb, acc);
        }
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); }
    }
    const int col = n0 + warp * 16 + n16;
    if (col < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = p + 2 * e;
            if (r < M) out[(long long)r * N + col] = f2bf(acc[e]);
        }
    }
}

// Router/prefill bf16 GEMM: 32x64x64 tiles (128 threads, 4 warps) to fill 40 SMs for N=256.
__global__ void __launch_bounds__(128)
q35_router_bf16_wmma_n64_kernel(const u16* __restrict__ A, const u16* __restrict__ W,
                                u16* __restrict__ out, int M, int N, int K) {
    constexpr int RBM = 32, RBN = 64, RBK = 64, RTH = 128, RLDA = 80;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1, p = lane >> 4, n16 = lane & 15;
    const int m0 = blockIdx.y * RBM, n0 = blockIdx.x * RBN;
    __shared__ __align__(32) u16 sA[RBM * RLDA], sB[RBN * RLDA];
    v8f_q acc[2];
    acc[0] = q_v8f_zero(); acc[1] = q_v8f_zero();
    int4 va[2], vw[4];
    auto fetch = [&](int kt) {
        const int k0 = kt * RBK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * RTH, arow = idx >> 3, aseg = idx & 7, ak = k0 + aseg * 8;
            va[it] = make_int4(0, 0, 0, 0);
            if (ak < K && m0 + arow < M) {
                const u16* ap = A + (long long)(m0 + arow) * K + ak;
                const int2 lo = *reinterpret_cast<const int2*>(ap), hi = *reinterpret_cast<const int2*>(ap + 4);
                va[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * RTH, brow = idx >> 3, bseg = idx & 7, bk = k0 + bseg * 8;
            vw[it] = make_int4(0, 0, 0, 0);
            if (bk < K && n0 + brow < N) {
                const u16* wp = W + (long long)(n0 + brow) * K + bk;
                const int2 lo = *reinterpret_cast<const int2*>(wp), hi = *reinterpret_cast<const int2*>(wp + 4);
                vw[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * RTH, arow = idx >> 3, aseg = idx & 7;
            *reinterpret_cast<int4*>(&sA[arow * RLDA + aseg * 8]) = va[it];
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * RTH, brow = idx >> 3, bseg = idx & 7;
            *reinterpret_cast<int4*>(&sB[brow * RLDA + bseg * 8]) = vw[it];
        }
    };
    const int nk = (K + RBK - 1) / RBK;
    fetch(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch(kt + 1);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            v16bf_q fa = q_load_frag_bf16(&sA[(warp_m * 16 + n16) * RLDA + ks * 16]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                v16bf_q fb = q_load_frag_bf16(&sB[(warp_n * 32 + j * 16 + n16) * RLDA + ks * 16]);
                acc[j] = q_wmma_bf16(fa, fb, acc[j]);
            }
        }
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = n0 + warp_n * 32 + j * 16 + n16;
        if (col >= N) continue;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + warp_m * 16 + p + 2 * e;
            if (r < M) out[(long long)r * N + col] = f2bf(acc[j][e]);
        }
    }
}

// Router/prefill small bf16 GEMM: 64x128x64 WMMA tiles, double-buffered global->shared.
// Grid = ceil(N/128) x ceil(M/64) = 38 blocks for M=1171,N=256 (vs 5 blocks for 256x256).
__global__ void __launch_bounds__(256)
q35_router_bf16_wmma_kernel(const u16* __restrict__ A, const u16* __restrict__ W,
                            u16* __restrict__ out, int M, int N, int K) {
    constexpr int RBM = 64, RBN = 128, RBK = 64, RTH = 256, RLDA = 80;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1, p = lane >> 4, n16 = lane & 15;
    const int m0 = blockIdx.y * RBM, n0 = blockIdx.x * RBN;
    __shared__ __align__(32) u16 sA[RBM * RLDA], sB[RBN * RLDA];
    v8f_q acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = q_v8f_zero();
    int4 va[2], vw[4];
    auto fetch = [&](int kt) {
        const int k0 = kt * RBK;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * RTH, arow = idx >> 3, aseg = idx & 7, ak = k0 + aseg * 8;
            va[it] = make_int4(0, 0, 0, 0);
            if (ak < K && m0 + arow < M) {
                const u16* ap = A + (long long)(m0 + arow) * K + ak;
                const int2 lo = *reinterpret_cast<const int2*>(ap), hi = *reinterpret_cast<const int2*>(ap + 4);
                va[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * RTH, brow = idx >> 3, bseg = idx & 7, bk = k0 + bseg * 8;
            vw[it] = make_int4(0, 0, 0, 0);
            if (bk < K && n0 + brow < N) {
                const u16* wp = W + (long long)(n0 + brow) * K + bk;
                const int2 lo = *reinterpret_cast<const int2*>(wp), hi = *reinterpret_cast<const int2*>(wp + 4);
                vw[it] = make_int4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * RTH, arow = idx >> 3, aseg = idx & 7;
            *reinterpret_cast<int4*>(&sA[arow * RLDA + aseg * 8]) = va[it];
        }
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * RTH, brow = idx >> 3, bseg = idx & 7;
            *reinterpret_cast<int4*>(&sB[brow * RLDA + bseg * 8]) = vw[it];
        }
    };
    const int nk = (K + RBK - 1) / RBK;
    fetch(0);
    store();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) fetch(kt + 1);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            v16bf_q fa = q_load_frag_bf16(&sA[(warp_m * 16 + n16) * RLDA + ks * 16]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v16bf_q fb = q_load_frag_bf16(&sB[(warp_n * 64 + j * 16 + n16) * RLDA + ks * 16]);
                acc[j] = q_wmma_bf16(fa, fb, acc[j]);
            }
        }
        if (kt + 1 < nk) { __syncthreads(); store(); __syncthreads(); }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = n0 + warp_n * 64 + j * 16 + n16;
        if (col >= N) continue;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + warp_m * 16 + p + 2 * e;
            if (r < M) out[(long long)r * N + col] = f2bf(acc[j][e]);
        }
    }
}

// shared_expert_gate: out[m] = bf16(x[m] . w[0]) for bf16 vectors K=2048
__global__ void __launch_bounds__(256)
q35_bf16_dot1_kernel(const u16* __restrict__ x, const u16* __restrict__ w, u16* __restrict__ out, int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* xr = x + (long long)m * K;
    float acc = 0.0f;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float xv[8], wv[8];
        ld8_bf16_a8(xr + k0, xv);
        ld8_bf16_a8(w + k0, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc += xv[i] * wv[i];
    }
    acc = block_reduce_sum(acc, sh);
    if (tid == 0) out[m] = f2bf(acc);
}

// ---------------- lm_head bf16 GEMV + argmax ----------------
// Grid: ceil(VOCAB/8) blocks, 256 threads (8 warps, one row each).
__device__ __forceinline__ float lm_err_none() { return 0.0f; }
__global__ void __launch_bounds__(256)
q35_lm_head_kernel(const u16* __restrict__ x, const u16* __restrict__ W, int V, int K,
                   float* __restrict__ part_max, int* __restrict__ part_arg, int write_logits,
                   u16* __restrict__ logits) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = blockIdx.x * 8 + warp;
    __shared__ float smax[8];
    __shared__ int sarg[8];
    __shared__ __align__(16) u16 sx[2048];
    if (K == 2048) {
        for (int k0 = tid * 8; k0 < 2048; k0 += 256 * 8) {
            const int2 lo = *reinterpret_cast<const int2*>(x + k0);
            const int2 hi = *reinterpret_cast<const int2*>(x + k0 + 4);
            int2* d = reinterpret_cast<int2*>(sx + k0);
            d[0] = lo;
            d[1] = hi;
        }
    }
    __syncthreads();
    if (row < V) {
        const u16* wr = W + (long long)row * K;
        float acc = 0.0f;
        for (int k0 = lane * 16; k0 < K; k0 += 512) {
            float xv[16], wv[16];
            if (K == 2048) {
                ld8_bf16_a8(sx + k0, xv);
                ld8_bf16_a8(sx + k0 + 8, xv + 8);
            } else {
                ld8_bf16_a8(x + k0, xv);
                ld8_bf16_a8(x + k0 + 8, xv + 8);
            }
            ld8_bf16_a8(wr + k0, wv);
            ld8_bf16_a8(wr + k0 + 8, wv + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc += xv[i] * wv[i];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            const u16 b = f2bf(acc);
            const float v = bf2f(b);
            if (write_logits) logits[row] = b;
            // per-warp max/arg
            smax[warp] = v;
            sarg[warp] = row;
        }
    } else if (lane == 0) {
        smax[warp] = -1e30f;
        sarg[warp] = 0;
    }
    __syncwarp();
    if (lane == 0) {
        // store into shared (lane 0 of each warp)
        // handled below via shared arrays indexed by warp
    }
    // each warp's lane0 wrote smax/sarg; reduce across the 8 warps by thread 0
    __syncthreads();
    if (tid == 0) {
        float bm = -1e30f;
        int ba = 0;
        const int base = blockIdx.x * 8;
        for (int w = 0; w < 8; ++w) {
            const int rr = base + w;
            if (rr >= V) continue;
            if (smax[w] > bm) { bm = smax[w]; ba = sarg[w]; }
        }
        part_max[blockIdx.x] = bm;
        part_arg[blockIdx.x] = ba;
    }
}
// lm_head per-row int8 GEMV (x pre-quantized per token to qx/xs; K=2048)
__global__ void __launch_bounds__(256)
q35_lm_head_i8_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                      const signed char* __restrict__ W, const float* __restrict__ ws,
                      int V, int K, float* __restrict__ part_max, int* __restrict__ part_arg,
                      int write_logits, u16* __restrict__ logits) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ __align__(16) signed char sx[2048];
    __shared__ float smax[8];
    __shared__ int sarg[8];
    if (K == 2048) {
        *reinterpret_cast<int2*>(sx + tid * 8) = *reinterpret_cast<const int2*>(xq + tid * 8);
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    if (row < V) {
        const signed char* wr = W + (long long)row * K;
        int acc = 0;
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            const int2 w0 = *reinterpret_cast<const int2*>(wr + k0);
            const int2 s0 = *reinterpret_cast<const int2*>(sx + k0);
            acc += dot_i8x8(w0, s0);
        }
        acc = warp_reduce_sum_i(acc);
        if (lane == 0) {
            const float v = (float)acc * xs[0] * ws[row];
            const u16 b = f2bf(v);
            if (write_logits) logits[row] = b;
            smax[warp] = bf2f(b);
            sarg[warp] = row;
        }
    } else if (lane == 0) {
        smax[warp] = -1e30f;
        sarg[warp] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = -1e30f;
        int ba = 0;
        const int base = blockIdx.x * 8;
        for (int w = 0; w < 8; ++w) {
            const int rr = base + w;
            if (rr >= V) continue;
            if (smax[w] > bm) { bm = smax[w]; ba = sarg[w]; }
        }
        part_max[blockIdx.x] = bm;
        part_arg[blockIdx.x] = ba;
    }
}
__global__ void q35_argmax_reduce_kernel(const float* part_max, const int* part_arg, int nb, int* out_id) {
    __shared__ float sm[8];
    __shared__ int sa[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float best = -1e30f;
    int barg = 0;
    for (int i = tid; i < nb; i += blockDim.x) {
        const float v = part_max[i];
        if (v > best || (v == best && part_arg[i] < barg)) { best = v; barg = part_arg[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best, off, 32);
        const int oa = __shfl_xor(barg, off, 32);
        if (ov > best || (ov == best && oa < barg)) { best = ov; barg = oa; }
    }
    if (lane == 0) { sm[warp] = best; sa[warp] = barg; }
    __syncthreads();
    if (tid == 0) {
        const int nw = blockDim.x >> 5;
        float bv = -1e30f;
        int bi = 0;
        for (int w = 0; w < nw; ++w) {
            if (sm[w] > bv || (sm[w] == bv && sa[w] < bi)) { bv = sm[w]; bi = sa[w]; }
        }
        *out_id = bi;
    }
}

// Batched lm_head int8 GEMV (K=2048), compile-time M for unrolled register accumulators.
template <int M>
__global__ void __launch_bounds__(256)
q35_lm_head_i8_batch_tmpl_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                                 const signed char* __restrict__ W, const float* __restrict__ ws,
                                 int V, int K, float* __restrict__ part_max,
                                 int* __restrict__ part_arg) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ __align__(16) signed char sx[M * 2048];
    __shared__ float smax[8 * M];
    __shared__ int sarg[8 * M];
    if (K == 2048) {
        #pragma unroll
        for (int t = 0; t < M; ++t)
            *reinterpret_cast<int2*>(sx + t * 2048 + tid * 8) =
                *reinterpret_cast<const int2*>(xq + (long long)t * K + tid * 8);
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + warp;
    int acc[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) acc[t] = 0;
    if (row < V) {
        const signed char* wr = W + (long long)row * K;
        #pragma unroll 2
        for (int k0 = lane * 8; k0 < K; k0 += 256) {
            const int2 w0 = *reinterpret_cast<const int2*>(wr + k0);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const int2 s0 = *reinterpret_cast<const int2*>(sx + t * 2048 + k0);
                acc[t] += dot_i8x8(w0, s0);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            int a = warp_reduce_sum_i(acc[t]);
            if (lane == 0) {
                const u16 b = f2bf((float)a * xs[t] * ws[row]);
                smax[warp * M + t] = bf2f(b);
                sarg[warp * M + t] = row;
            }
        }
    } else if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < M; ++t) { smax[warp * M + t] = -1e30f; sarg[warp * M + t] = 0; }
    }
    __syncthreads();
    if (tid < M) {
        const int t = tid, nb = (V + 7) / 8;
        float bm = -1e30f;
        int ba = 0;
        const int base = blockIdx.x * 8;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (base + w >= V) continue;
            const float v = smax[w * M + t];
            if (v > bm) { bm = v; ba = sarg[w * M + t]; }
        }
        part_max[(long long)t * nb + blockIdx.x] = bm;
        part_arg[(long long)t * nb + blockIdx.x] = ba;
    }
}

// ---------------- embedding ----------------
__global__ void q35_embed_kernel(const u16* __restrict__ emb, const int* __restrict__ ids, u16* __restrict__ h,
                                 int T, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int id = ids[t];
    const int tid = threadIdx.x;
    const u16* src = emb + (long long)id * K;
    u16* dst = h + (long long)t * K;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) cp8_bf16_a8(dst + k0, src + k0);
}

// ---------------- GemmaRMSNorm (weight already includes +1, fp32) ----------------
// Fused residual add + Gemma RMSNorm: h_out = bf16(h + d); norm = bf16((h+d) * rsqrt(mean+eps) * w)
__global__ void __launch_bounds__(256)
q35_add_gemma_norm_kernel(const u16* __restrict__ h, const u16* __restrict__ d, const float* __restrict__ w,
                          u16* __restrict__ h_out, u16* __restrict__ norm_out, int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* hr = h + (long long)row * K;
    const u16* dr = d + (long long)row * K;
    u16* hor = h_out + (long long)row * K;
    u16* nor = norm_out + (long long)row * K;
    float local = 0.0f;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float hv[8], dv[8];
        ld8_bf16_a8(hr + k0, hv);
        ld8_bf16_a8(dr + k0, dv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) { float sv = hv[i] + dv[i]; local += sv * sv; }
    }
    local = block_reduce_sum(local, sh);
    const float rms = rsqrtf(local / (float)K + eps);
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float hv[8], dv[8], sv[8], outv[8];
        ld8_bf16_a8(hr + k0, hv);
        ld8_bf16_a8(dr + k0, dv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sv[i] = hv[i] + dv[i];
            outv[i] = sv[i] * rms * w[k0 + i];
        }
        st8_bf16(hor + k0, sv);
        st8_bf16(nor + k0, outv);
    }
}
// P4: fused MoE routed/shared combine + residual add + GemmaRMSNorm (+ int8 quant for next layer)
template <bool DO_QUANT>
__global__ void __launch_bounds__(256)
q35_combine_shared_norm_kernel(const u16* __restrict__ h, const u16* __restrict__ routed,
                               const u16* __restrict__ shared, const u16* __restrict__ gate_logit,
                               const float* __restrict__ w, u16* __restrict__ h_out,
                               u16* __restrict__ norm_out, signed char* __restrict__ qx,
                               float* __restrict__ xs, int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8], shm[8];
    const int k0 = tid * 8;
    const long long off = (long long)row * K + k0;
    float hv[8], rv[8], sv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        hv[i] = bf2f(h[off + i]);
        rv[i] = bf2f(routed[off + i]);
        sv[i] = bf2f(shared[off + i]);
    }
    const float sig = 1.0f / (1.0f + expf(-bf2f(gate_logit[row])));
    float local = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float scaled = bf2f(f2bf(sig * sv[i]));
        const float sub = bf2f(f2bf(rv[i] + scaled));
        hv[i] = hv[i] + sub;
        local += hv[i] * hv[i];
    }
    local = block_reduce_sum(local, sh);
    const float rms = rsqrtf(local / (float)K + eps);
    u16 nb[8];
    float nv[8], amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nb[i] = f2bf(hv[i] * rms * w[k0 + i]);
        if (DO_QUANT) {
            nv[i] = bf2f(nb[i]);
            amax = fmaxf(amax, fabsf(nv[i]));
        }
    }
    st8_bf16(h_out + (long long)row * K + k0, hv);
    *reinterpret_cast<int4*>(norm_out + (long long)row * K + k0) = *reinterpret_cast<const int4*>(nb);
    if (DO_QUANT) {
        amax = block_reduce_max(amax, shm);
        const float scale = fmaxf(amax, 1e-10f) * (1.0f / 127.0f);
        const float inv = 1.0f / scale;
        if (tid == 0) xs[row] = scale;
        signed char q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            q[i] = (signed char)fminf(fmaxf(round_away(nv[i] * inv), -127.0f), 127.0f);
        *reinterpret_cast<int2*>(qx + (long long)row * K + k0) = *reinterpret_cast<const int2*>(q);
    }
}

// P4: fused residual add + GemmaRMSNorm + per-token absmax int8 quant (K=2048 single chunk/thread)
__global__ void __launch_bounds__(256)
q35_add_gemma_norm_quant_kernel(const u16* __restrict__ h, const u16* __restrict__ d,
                                const float* __restrict__ w, u16* __restrict__ h_out,
                                u16* __restrict__ norm_out, signed char* __restrict__ qx,
                                float* __restrict__ xs, int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8], shm[8];
    const u16* hr = h + (long long)row * K;
    const u16* dr = d + (long long)row * K;
    u16* hor = h_out + (long long)row * K;
    u16* nor = norm_out + (long long)row * K;
    const int k0 = tid * 8;
    float hv[8], dv[8], sv[8], local = 0.0f;
    ld8_bf16_a8(hr + k0, hv);
    ld8_bf16_a8(dr + k0, dv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { sv[i] = hv[i] + dv[i]; local += sv[i] * sv[i]; }
    local = block_reduce_sum(local, sh);
    const float rms = rsqrtf(local / (float)K + eps);
    u16 nb[8];
    float nv[8], amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nb[i] = f2bf(sv[i] * rms * w[k0 + i]);
        nv[i] = bf2f(nb[i]);
        amax = fmaxf(amax, fabsf(nv[i]));
    }
    st8_bf16(hor + k0, sv);
    *reinterpret_cast<int4*>(nor + k0) = *reinterpret_cast<const int4*>(nb);
    amax = block_reduce_max(amax, shm);
    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 127.0f);
    const float inv = 1.0f / scale;
    if (tid == 0) xs[row] = scale;
    signed char q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        q[i] = (signed char)fminf(fmaxf(round_away(nv[i] * inv), -127.0f), 127.0f);
    *reinterpret_cast<int2*>(qx + (long long)row * K + k0) = *reinterpret_cast<const int2*>(q);
}
__global__ void __launch_bounds__(256)
q35_gemma_norm_kernel(const u16* __restrict__ h, const float* __restrict__ w, u16* __restrict__ norm_out,
                      int M, int K, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* hr = h + (long long)row * K;
    u16* nor = norm_out + (long long)row * K;
    float local = 0.0f;
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float hv[8];
        ld8_bf16_a8(hr + k0, hv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) local += hv[i] * hv[i];
    }
    local = block_reduce_sum(local, sh);
    const float rms = rsqrtf(local / (float)K + eps);
    for (int k0 = tid * 8; k0 < K; k0 += 256 * 8) {
        float hv[8], outv[8];
        ld8_bf16_a8(hr + k0, hv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) outv[i] = hv[i] * rms * w[k0 + i];
        st8_bf16(nor + k0, outv);
    }
}

// ---------------- shared expert silu(gate)*up (no quant) ----------------
__global__ void q35_silu_mul_kernel(const u16* __restrict__ gate, const u16* __restrict__ up,
                                    u16* __restrict__ out, int M, int I) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const u16* gr = gate + (long long)row * I;
    const u16* ur = up + (long long)row * I;
    u16* orow = out + (long long)row * I;
    for (int c0 = tid * 8; c0 < I; c0 += 256 * 8) {
        float gv[8], uv[8], ov[8];
        ld8_bf16_a8(gr + c0, gv);
        ld8_bf16_a8(ur + c0, uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sv = gv[i] / (1.0f + expf(-gv[i]));
            ov[i] = sv * uv[i];
        }
        st8_bf16(orow + c0, ov);
    }
}

// NPU raw-int32 C consumer: C[Mpad, n_npu] -> out[T, n_total] columns [n_off, n_off+n_npu).
__global__ void __launch_bounds__(256)
q35_npu_qkv_consumer_kernel(const int* __restrict__ C, const float* __restrict__ xs,
                            const float* __restrict__ ws, u16* __restrict__ out,
                            int T, int n_total, int n_off, int n_npu) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const float x = xs[row];
    const int* crow = C + (long long)row * n_npu;
    u16* orow = out + (long long)row * n_total + n_off;
    for (int j = threadIdx.x; j < n_npu; j += blockDim.x) {
        const float v = (float)crow[j] * x * ws[n_off + j];
        orow[j] = f2bf(v);
    }
}

// NPU dual-output consumer: C[Mpad, n1+n2] -> out1 cols [off1,off1+n1) and out2 cols [off2,off2+n2).
__global__ void __launch_bounds__(256)
q35_npu_dual_consumer_kernel(const int* __restrict__ C, const float* __restrict__ xs,
                             const float* __restrict__ ws1, u16* __restrict__ out1, int total1,
                             int off1, int n1, const float* __restrict__ ws2, u16* __restrict__ out2,
                             int total2, int off2, int n2, int T) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const float x = xs[row];
    const int* crow = C + (long long)row * (n1 + n2);
    u16* o1 = out1 + (long long)row * total1 + off1;
    u16* o2 = out2 + (long long)row * total2 + off2;
    for (int j = threadIdx.x; j < n1; j += blockDim.x)
        o1[j] = f2bf((float)crow[j] * x * ws1[off1 + j]);
    for (int j = threadIdx.x; j < n2; j += blockDim.x)
        o2[j] = f2bf((float)crow[n1 + j] * x * ws2[off2 + j]);
}
