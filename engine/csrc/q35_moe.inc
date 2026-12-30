// MoE kernels: routing top-k softmax, D2 grouped GEMV decode (T=1),
// P1 grouped WMMA prefill (gate/up + down), activation+quant and combine.

__global__ void __launch_bounds__(256)
q35_topk_softmax_kernel(const u16* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts,
                        int T, int E) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float p[256];
    __shared__ unsigned char used[256];
    __shared__ float sh[8];
    __shared__ float sm[8];
    __shared__ int si[8];
    const int lane = tid & 31, warp = tid >> 5;
    float v = (tid < E) ? bf2f(logits[(long long)t * E + tid]) : -1e30f;
    const float mx = block_reduce_max(v, sh);
    const float ex = (tid < E) ? expf(v - mx) : 0.0f;
    const float sum = block_reduce_sum(ex, sh);
    p[tid] = (tid < E) ? ex / sum : -1.0f;
    used[tid] = 0;
    __syncthreads();
    for (int k = 0; k < 8; ++k) {
        float best = used[tid] ? -1.0f : p[tid];
        int bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { sm[warp] = best; si[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            const int nw = blockDim.x >> 5;
            float bv = -1.0f;
            int bidx = 0;
            for (int w = 0; w < nw; ++w) {
                if (sm[w] > bv || (sm[w] == bv && si[w] < bidx)) { bv = sm[w]; bidx = si[w]; }
            }
            ids[(long long)t * 8 + k] = bidx;
            wts[(long long)t * 8 + k] = p[bidx];
            used[bidx] = 1;
        }
        __syncthreads();
    }
    // norm_topk_prob=True (SGLang/Qwen3.5 default): renormalize top-8 weights to sum 1
    if (tid == 0) {
        float sw = 0.0f;
        for (int k = 0; k < 8; ++k) sw += wts[(long long)t * 8 + k];
        sw = fmaxf(sw, 1e-10f);
        for (int k = 0; k < 8; ++k) wts[(long long)t * 8 + k] /= sw;
    }
}

// Single-warp top-8 softmax (E=256, 8 experts/lane) + renormalize; grid = T blocks x 32 threads.
__global__ void __launch_bounds__(32)
q35_topk_softmax_warp_kernel(const u16* __restrict__ logits, int* __restrict__ ids,
                             float* __restrict__ wts, int T, int E) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;
    // Map lane + j*32 to match the original 8-warp block reduction order (bitwise same sum).
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane + j * 32;
        v[j] = (idx < E) ? bf2f(logits[(long long)t * E + idx]) : -1e30f;
    }
    float mx = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, v[j]);
    mx = warp_reduce_max(mx);
    float ex[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) ex[j] = ((lane + j * 32) < E) ? __expf(v[j] - mx) : 0.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum += warp_reduce_sum(ex[j]);
    const float inv_sum = 1.0f / sum;
    float p[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = ((lane + j * 32) < E) ? ex[j] * inv_sum : -1.0f;
    unsigned used = 0;
    float* wrow = wts + (long long)t * 8;
    int* irow = ids + (long long)t * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best = -1.0f;
        int bi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane + j * 32;
            if (!(used & (1u << j)) && p[j] > best) { best = p[j]; bi = idx; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (lane + j * 32 == bi) used |= (1u << j);
        if (lane == 0) { irow[k] = bi; wrow[k] = best; }
    }
    if (lane == 0) {
        float sw = 0.0f;
        for (int k = 0; k < 8; ++k) sw += wrow[k];
        sw = fmaxf(sw, 1e-10f);
        for (int k = 0; k < 8; ++k) wrow[k] /= sw;
    }
}

// D2 gate/up decode: grid (8 * (512/8)), block 128 threads = 8 rows x 16 lanes.
__global__ void __launch_bounds__(128)
q35_moe_gateup_decode_kernel(const signed char* __restrict__ xq, const float* __restrict__ xs,
                             const int* __restrict__ topk_ids,
                             const signed char* const* __restrict__ wg_ptrs,
                             const signed char* const* __restrict__ wu_ptrs,
                             const u16* const* __restrict__ sg_ptrs,
                             const u16* const* __restrict__ su_ptrs,
                             u16* __restrict__ inter, int K, int I) {
    __shared__ signed char sx[2048];
    const int tid = threadIdx.x;
    const int pair = blockIdx.x / 64;
    const int ntile = blockIdx.x % 64;
    const int r = tid >> 4, j = tid & 15;
    const int n = ntile * 8 + r;
    // load pre-quantized x (K=2048 bytes = 256 int2 chunks)
    for (int c = tid; c < K / 8; c += 128) {
        *reinterpret_cast<int2*>(sx + c * 8) = *reinterpret_cast<const int2*>(xq + c * 8);
    }
    __syncthreads();
    const int e = topk_ids[pair];
    const signed char* wg = wg_ptrs[e] + (long long)n * K;
    const signed char* wu = wu_ptrs[e] + (long long)n * K;
    int ag = 0, au = 0;
    for (int k0 = j * 8; k0 < K; k0 += 16 * 8) {
        const int2 sv = *reinterpret_cast<const int2*>(sx + k0);
        const int2 gv = *reinterpret_cast<const int2*>(wg + k0);
        const int2 uv = *reinterpret_cast<const int2*>(wu + k0);
        ag += dot_i8x8(gv, sv);
        au += dot_i8x8(uv, sv);
    }
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
        ag += __shfl_xor(ag, off, 32);
        au += __shfl_xor(au, off, 32);
    }
    if (j == 0) {
        const float xscale = xs[0];
        const float sg = bf2f(sg_ptrs[e][n]);
        const float su = bf2f(su_ptrs[e][n]);
        const float g = bf2f(f2bf((float)ag * xscale * sg));
        const float u = bf2f(f2bf((float)au * xscale * su));
        const float sv = g / (1.0f + expf(-g));
        inter[(long long)pair * I + n] = f2bf(sv * u);
    }
}

// D2 down + combine decode: grid (H/16), block 128 threads = 16 rows x 8 lanes.
__global__ void __launch_bounds__(128)
q35_moe_down_combine_decode_kernel(const u16* __restrict__ inter, const int* __restrict__ topk_ids,
                                   const float* __restrict__ topk_w,
                                   const signed char* const* __restrict__ wd_ptrs,
                                   const u16* const* __restrict__ sd_ptrs,
                                   u16* __restrict__ out, int H, int I, int TOPK, float routed_scale) {
    __shared__ signed char sq[512];
    __shared__ float sh[4];
    const int tid = threadIdx.x;
    const int rrow = tid >> 3, j = tid & 7;
    const int n = blockIdx.x * 16 + rrow;
    float total = 0.0f;
    for (int slot = 0; slot < TOPK; ++slot) {
        const int e = topk_ids[slot];
        const u16* ip = inter + (long long)slot * I;
        // per-pair quant of inter (I=512)
        float amax = 0.0f;
        for (int c = tid; c < I / 4; c += 128) {
            const int2 raw = *reinterpret_cast<const int2*>(ip + c * 4);
            const unsigned int w0 = (unsigned int)raw.x, w1 = (unsigned int)raw.y;
            const float v0 = bf2f((u16)(w0 & 0xffffu)), v1 = bf2f((u16)(w0 >> 16));
            const float v2 = bf2f((u16)(w1 & 0xffffu)), v3 = bf2f((u16)(w1 >> 16));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
        // block max across 4 warps
        amax = warp_reduce_max(amax);
        if ((tid & 31) == 0) sh[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0) {
            float m = sh[0];
            for (int i = 1; i < 4; ++i) m = fmaxf(m, sh[i]);
            sh[0] = m;
        }
        __syncthreads();
        const float scale = fmaxf(sh[0], 1e-10f) * (1.0f / 127.0f);
        const float inv = 1.0f / scale;
        for (int c = tid; c < I / 4; c += 128) {
            const int2 raw = *reinterpret_cast<const int2*>(ip + c * 4);
            const unsigned int w0 = (unsigned int)raw.x, w1 = (unsigned int)raw.y;
            float v[4] = {bf2f((u16)(w0 & 0xffffu)), bf2f((u16)(w0 >> 16)),
                          bf2f((u16)(w1 & 0xffffu)), bf2f((u16)(w1 >> 16))};
            signed char q[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                q[i] = (signed char)fminf(fmaxf(round_away(v[i] * inv), -127.0f), 127.0f);
            *reinterpret_cast<int*>(sq + c * 4) = *reinterpret_cast<const int*>(q);
        }
        __syncthreads();
        const signed char* wd = wd_ptrs[e] + (long long)n * I;
        int acc = 0;
        for (int k0 = j * 8; k0 < I; k0 += 8 * 8) {
            const int2 sv = *reinterpret_cast<const int2*>(sq + k0);
            const int2 wv = *reinterpret_cast<const int2*>(wd + k0);
            acc += dot_i8x8(wv, sv);
        }
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) acc += __shfl_xor(acc, off, 32);
        if (j == 0) {
            const float ws = bf2f(sd_ptrs[e][n]);
            const float rw = topk_w[slot];
            total += bf2f(f2bf((float)acc * scale * ws * rw));
        }
        __syncthreads();
    }
    if (j == 0) out[n] = f2bf(total * routed_scale);
}

// ---------------- D2 v2: decode MoE (full-warp rows, prequantized inter, high parallelism) ----------------
__global__ void __launch_bounds__(256)
q35_moe_gateup_decode_v2(const signed char* __restrict__ xq, const float* __restrict__ xs,
                         const int* __restrict__ topk_ids,
                         const signed char* const* __restrict__ wg_ptrs,
                         const signed char* const* __restrict__ wu_ptrs,
                         const u16* const* __restrict__ sg_ptrs,
                         const u16* const* __restrict__ su_ptrs,
                         u16* __restrict__ inter, int K, int I) {
    __shared__ signed char sx[2048];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pair = blockIdx.y;
    const int n = blockIdx.x * 8 + warp;
    for (int c = tid; c < K / 8; c += 256)
        *reinterpret_cast<int2*>(sx + c * 8) = *reinterpret_cast<const int2*>(xq + c * 8);
    __syncthreads();
    if (n >= I) return;
    const int e = topk_ids[pair];
    const signed char* wg = wg_ptrs[e] + (long long)n * K;
    const signed char* wu = wu_ptrs[e] + (long long)n * K;
    int ag = 0, au = 0;
    for (int k0 = lane * 16; k0 < K; k0 += 512) {
        const int2 s0 = *reinterpret_cast<const int2*>(sx + k0);
        const int2 s1 = *reinterpret_cast<const int2*>(sx + k0 + 8);
        const int2 g0 = *reinterpret_cast<const int2*>(wg + k0);
        const int2 g1 = *reinterpret_cast<const int2*>(wg + k0 + 8);
        const int2 u0 = *reinterpret_cast<const int2*>(wu + k0);
        const int2 u1 = *reinterpret_cast<const int2*>(wu + k0 + 8);
        ag += dot_i8x8(g0, s0) + dot_i8x8(g1, s1);
        au += dot_i8x8(u0, s0) + dot_i8x8(u1, s1);
    }
    ag = warp_reduce_sum_i(ag);
    au = warp_reduce_sum_i(au);
    if (lane == 0) {
        const float xscale = xs[0];
        const float sg = bf2f(sg_ptrs[e][n]);
        const float su = bf2f(su_ptrs[e][n]);
        const float g = bf2f(f2bf((float)ag * xscale * sg));
        const float u = bf2f(f2bf((float)au * xscale * su));
        const float sv = g / (1.0f + expf(-g));
        inter[(long long)pair * I + n] = f2bf(sv * u);
    }
}

// D2 v3: decode MoE gate+up as two independent single-stream GEMVs (grid.y = 2*TOPK).
__global__ void __launch_bounds__(256)
q35_moe_gateup_gemv_decode(const signed char* __restrict__ xq, const float* __restrict__ xs,
                           const int* __restrict__ topk_ids,
                           const signed char* const* __restrict__ wg_ptrs,
                           const signed char* const* __restrict__ wu_ptrs,
                           const u16* const* __restrict__ sg_ptrs,
                           const u16* const* __restrict__ su_ptrs,
                           u16* __restrict__ gate_out, u16* __restrict__ up_out,
                           int K, int I, int TOPK) {
    __shared__ signed char sx[2048];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int by = blockIdx.y;
    const int is_up = (by >= TOPK);
    const int pair = is_up ? (by - TOPK) : by;
    const int n = blockIdx.x * 8 + warp;
    for (int c = tid * 16; c < K; c += 256 * 16)
        *reinterpret_cast<int4*>(sx + c) = *reinterpret_cast<const int4*>(xq + c);
    __syncthreads();
    if (n >= I) return;
    const int e = topk_ids[pair];
    const signed char* const* wp = is_up ? wu_ptrs : wg_ptrs;
    const u16* const* sp = is_up ? su_ptrs : sg_ptrs;
    u16* outp = is_up ? up_out : gate_out;
    const signed char* wr = wp[e] + (long long)n * K;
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
    if (lane == 0) {
        const float sc = bf2f(sp[e][n]);
        outp[(long long)pair * I + n] = f2bf((float)acc * xs[0] * sc);
    }
}

// Down decode as per-slot independent GEMVs (grid (H/8, TOPK)) + existing combine kernel.
__global__ void __launch_bounds__(256)
q35_moe_down_slot_decode_kernel(const signed char* __restrict__ iq, const float* __restrict__ isc,
                                const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                                const signed char* const* __restrict__ wd_ptrs,
                                const u16* const* __restrict__ sd_ptrs,
                                u16* __restrict__ out_pair, int H, int I, int TOPK) {
    __shared__ signed char sx[512];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int slot = blockIdx.y;
    const int e = topk_ids[slot];
    for (int c = tid; c < I / 8; c += 256)
        *reinterpret_cast<int2*>(sx + c * 8) = *reinterpret_cast<const int2*>(iq + (long long)slot * I + c * 8);
    __syncthreads();
    const int n = blockIdx.x * 8 + warp;
    if (n >= H) return;
    const signed char* wd = wd_ptrs[e] + (long long)n * I;
    int acc = 0;
    const int cs = I >> 8;
    for (int it = 0; it < cs; ++it) {
        const int c = (it + warp) % cs;
        const int k0 = c * 256 + lane * 8;
        const int2 w0 = *reinterpret_cast<const int2*>(wd + k0);
        const int2 s0 = *reinterpret_cast<const int2*>(sx + k0);
        acc += dot_i8x8(w0, s0);
    }
    acc = warp_reduce_sum_i(acc);
    if (lane == 0) {
        const float sc = bf2f(sd_ptrs[e][n]);
        out_pair[(long long)slot * H + n] = f2bf((float)acc * isc[slot] * sc * topk_w[slot]);
    }
}

__global__ void __launch_bounds__(128)
q35_moe_quant_decode_kernel(const u16* __restrict__ inter, signed char* __restrict__ iq,
                            float* __restrict__ isc, int I) {
    __shared__ float sh[4];
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const u16* ip = inter + (long long)p * I;
    const int2 raw = *reinterpret_cast<const int2*>(ip + tid * 4);
    const unsigned int w0 = (unsigned int)raw.x, w1 = (unsigned int)raw.y;
    const float v0 = bf2f((u16)(w0 & 0xffffu)), v1 = bf2f((u16)(w0 >> 16));
    const float v2 = bf2f((u16)(w1 & 0xffffu)), v3 = bf2f((u16)(w1 >> 16));
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);
    if ((tid & 31) == 0) sh[tid >> 5] = amax;
    __syncthreads();
    const float m = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const float scale = fmaxf(m, 1e-10f) * (1.0f / 127.0f);
    const float inv = 1.0f / scale;
    if (tid == 0) isc[p] = scale;
    const float vals[4] = {v0, v1, v2, v3};
    signed char q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = (signed char)fminf(fmaxf(round_away(vals[i] * inv), -127.0f), 127.0f);
    *reinterpret_cast<int*>(iq + (long long)p * I + tid * 4) = *reinterpret_cast<const int*>(q);
}

__global__ void __launch_bounds__(256)
q35_moe_down_decode_kernel(const signed char* __restrict__ iq, const float* __restrict__ isc,
                           const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                           const signed char* const* __restrict__ wd_ptrs,
                           const u16* const* __restrict__ sd_ptrs,
                           u16* __restrict__ out, int H, int I, int TOPK, float routed_scale) {
    __shared__ signed char sx[4096];
    __shared__ float sscale[8];
    __shared__ float sw[8];
    __shared__ int se[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = blockIdx.x * 8 + warp;
    for (int c = tid * 16; c < TOPK * I; c += 256 * 16)
        *reinterpret_cast<int4*>(sx + c) = *reinterpret_cast<const int4*>(iq + c);
    if (tid < TOPK) {
        se[tid] = topk_ids[tid];
        sscale[tid] = isc[tid];
        sw[tid] = topk_w[tid];
    }
    __syncthreads();
    if (n >= H) return;
    float total = 0.0f;
    for (int s = 0; s < TOPK; ++s) {
        const signed char* wd = wd_ptrs[se[s]] + (long long)n * I;
        int acc = 0;
        for (int k0 = lane * 16; k0 < I; k0 += 512) {
            const int4 w0 = *reinterpret_cast<const int4*>(wd + k0);
            const int4 s0 = *reinterpret_cast<const int4*>(sx + s * I + k0);
            acc += q_dot_i8x16(w0, s0);
        }
        acc = warp_reduce_sum_i(acc);
        if (lane == 0) {
            const float ws = bf2f(sd_ptrs[se[s]][n]);
            total += bf2f(f2bf((float)acc * sscale[s] * ws * sw[s]));
        }
    }
    if (lane == 0) out[n] = f2bf(total * routed_scale);
}

// ---------------- P1 v2: BM=64 grouped WMMA kernel (less long-tail padding, still weight-read once at avg<=64) ----------------
constexpr int MOE_BM = 64;
constexpr int M64_BM = 64, M64_BN = 256, M64_BK = 128, M64_LDS = 136;
constexpr int M64_WN = 8, M64_WM = 2, M64_WARPS = 16, M64_THREADS = 512;
constexpr int M64_SEGS = M64_BK / 16;
constexpr int M64_LI = (M64_BM + M64_BN) * M64_SEGS / M64_THREADS;
constexpr int M64_WMF = M64_BM / (M64_WM * 16), M64_WNF = M64_BN / (M64_WN * 16);

template <bool IS_DOWN>
__global__ void __launch_bounds__(M64_THREADS)
q35_moe_gemm_group_kernel64(const signed char* __restrict__ A, const int* __restrict__ pair_orig,
                            const int* __restrict__ tile_expert, const int* __restrict__ tile_pos0,
                            const int* __restrict__ tile_nvalid,
                            const signed char* const* __restrict__ w_ptrs,
                            const u16* const* __restrict__ ws_ptrs, const float* __restrict__ xs,
                            const float* __restrict__ extra_w, u16* __restrict__ out_pair,
                            int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / M64_WN, warp_n = warp % M64_WN;
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * M64_BN;
    const int e = tile_expert[tile];
    const int pos0 = tile_pos0[tile];
    const int nvalid = tile_nvalid[tile];
    const signed char* W = w_ptrs[e];
    const u16* ws = ws_ptrs[e];
    __shared__ __align__(16) signed char sAB[(M64_BM + M64_BN) * M64_LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + M64_BM * M64_LDS;
    QFragAcc acc[M64_WMF][M64_WNF];
    #pragma unroll
    for (int i = 0; i < M64_WMF; ++i)
        #pragma unroll
        for (int j = 0; j < M64_WNF; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    int a_rows = nvalid;
    if (a_rows > M64_BM) a_rows = M64_BM;
    int b_rows = N - n0;
    if (b_rows > M64_BN) b_rows = M64_BN;
    if (b_rows < 0) b_rows = 0;
    const int nk = K / M64_BK;
    const signed char* w_base = W + (long long)n0 * K;
    const int lds_seg = tid % M64_SEGS, lds_row0 = tid / M64_SEGS;
    int4 ra[M64_LI], rb[M64_LI];
    auto load_tile = [&](int kt) {
        const int k0 = kt * M64_BK + lds_seg * 16;
        #pragma unroll
        for (int it = 0; it < M64_LI; ++it) {
            const int r = lds_row0 + it * (M64_THREADS / M64_SEGS);
            if (r < a_rows) {
                const int orig = pair_orig[pos0 + r];
                const long long arow = IS_DOWN ? (long long)orig : (long long)(orig >> 3);
                ra[it] = *reinterpret_cast<const int4*>(A + arow * K + k0);
            } else {
                ra[it] = make_int4(0, 0, 0, 0);
            }
            rb[it] = (r >= M64_BM && r - M64_BM < b_rows)
                         ? ld16_i8_a8(w_base + (long long)(r - M64_BM) * K + k0)
                         : make_int4(0, 0, 0, 0);
        }
    };
    auto store_tile = [&]() {
        #pragma unroll
        for (int it = 0; it < M64_LI; ++it) {
            const int r = lds_row0 + it * (M64_THREADS / M64_SEGS);
            if (r < M64_BM) qstore_lds_i8(&sA[r * M64_LDS + lds_seg * 16], ra[it]);
            else qstore_lds_i8(&sB[(r - M64_BM) * M64_LDS + lds_seg * 16], rb[it]);
        }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < M64_SEGS; ++ks) {
            QFragA fa[M64_WMF];
            QFragB fb[M64_WNF];
            #pragma unroll
            for (int i = 0; i < M64_WMF; ++i) {
                const int row = warp_m * (16 * M64_WMF) + i * 16 + (lane & 15);
                qfill_i8(fa[i], *reinterpret_cast<const int2*>(sA + row * M64_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int j = 0; j < M64_WNF; ++j) {
                const int row = warp_n * (16 * M64_WNF) + j * 16 + (lane & 15);
                qfill_i8(fb[j], *reinterpret_cast<const int2*>(sB + row * M64_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int i = 0; i < M64_WMF; ++i)
                #pragma unroll
                for (int j = 0; j < M64_WNF; ++j) rocwmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
    }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    #pragma unroll
    for (int i = 0; i < M64_WMF; ++i) {
        const int m_loc0 = warp_m * (16 * M64_WMF) + i * 16;
        #pragma unroll
        for (int j = 0; j < M64_WNF; ++j) {
            const int frag_n = n0 + warp_n * (16 * M64_WNF) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8;
            const int m_loc = m_loc0 + r, gn = frag_n + c;
            if (m_loc < nvalid && gn + 7 < N) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                float vals[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q)
                    vals[q] = (float)scratch[r * 16 + c + q] * x * bf2f(ws[gn + q]) * ew;
                u16 packed[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) packed[q] = f2bf(vals[q]);
                *reinterpret_cast<int4*>(out_pair + (long long)orig * N + gn) =
                    *reinterpret_cast<const int4*>(packed);
            } else if (m_loc < nvalid) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                for (int q = 0; q < 8; ++q) {
                    const int n = gn + q;
                    if (n < N)
                        out_pair[(long long)orig * N + n] =
                            f2bf((float)scratch[r * 16 + c + q] * x * bf2f(ws[n]) * ew);
                }
            }
            __syncwarp();
        }
    }
}

// P1 packed-blocked grouped WMMA kernel64 (B layout [N/BN][K/BK][BN][BK] contiguous).
template <bool IS_DOWN>
__global__ void __launch_bounds__(M64_THREADS)
q35_moe_gemm_group_kernel32_packed(const signed char* __restrict__ A, const int* __restrict__ pair_orig,
                                   const int* __restrict__ tile_expert, const int* __restrict__ tile_pos0,
                                   const int* __restrict__ tile_nvalid,
                                   const signed char* const* __restrict__ w_ptrs_packed,
                                   const u16* const* __restrict__ ws_ptrs, const float* __restrict__ xs,
                                   const float* __restrict__ extra_w, u16* __restrict__ out_pair,
                                   int N, int K, int tile_off) {
    constexpr int A_LI = 1;
    constexpr int B_LI = M64_BN * M64_SEGS / M64_THREADS;  // 4
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / M64_WN, warp_n = warp % M64_WN;
    const int tile = blockIdx.y + tile_off;
    const int n_tile = blockIdx.x;
    const int n0 = n_tile * M64_BN;
    const int e = tile_expert[tile];
    const int pos0 = tile_pos0[tile];
    const int nvalid = tile_nvalid[tile];
    const signed char* Wp = w_ptrs_packed[e];
    const u16* ws = ws_ptrs[e];
    __shared__ __align__(16) signed char sAB[(32 + M64_BN) * M64_LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + 32 * M64_LDS;
    QFragAcc acc[1][2];
    #pragma unroll
    for (int i = 0; i < 1; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    int a_rows = nvalid;
    if (a_rows > 32) a_rows = 32;
    const int nk = K / M64_BK;
    const signed char* w_tile0 = Wp + (long long)n_tile * nk * M64_BN * M64_BK;
    const int a_seg = tid % M64_SEGS, a_row0 = tid / M64_SEGS;
    int4 ra[A_LI], rb[B_LI];
    auto load_tile = [&](int kt) {
        const int k0 = kt * M64_BK + a_seg * 16;
        {
            const int r = a_row0;
            if (r < a_rows) {
                const int orig = pair_orig[pos0 + r];
                const long long arow = IS_DOWN ? (long long)orig : (long long)(orig >> 3);
                ra[0] = *reinterpret_cast<const int4*>(A + arow * K + k0);
            } else {
                ra[0] = make_int4(0, 0, 0, 0);
            }
        }
        const int4* bt = reinterpret_cast<const int4*>(w_tile0 + (long long)kt * M64_BN * M64_BK);
        #pragma unroll
        for (int it = 0; it < B_LI; ++it) rb[it] = bt[tid + it * M64_THREADS];
    };
    auto store_tile = [&]() {
        if (a_row0 < 32) qstore_lds_i8(&sA[a_row0 * M64_LDS + a_seg * 16], ra[0]);
        #pragma unroll
        for (int it = 0; it < B_LI; ++it) {
            const int idx = tid + it * M64_THREADS;
            const int r = idx / M64_SEGS, seg = idx % M64_SEGS;
            qstore_lds_i8(&sB[r * M64_LDS + seg * 16], rb[it]);
        }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < M64_SEGS; ++ks) {
            QFragA fa[1];
            QFragB fb[2];
            #pragma unroll
            for (int i = 0; i < 1; ++i) {
                const int row = warp_m * (16 * 1) + i * 16 + (lane & 15);
                qfill_i8(fa[i], *reinterpret_cast<const int2*>(sA + row * M64_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = warp_n * (16 * 2) + j * 16 + (lane & 15);
                qfill_i8(fb[j], *reinterpret_cast<const int2*>(sB + row * M64_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int i = 0; i < 1; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) rocwmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
    }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    #pragma unroll
    for (int i = 0; i < 1; ++i) {
        const int m_loc0 = warp_m * (16 * 1) + i * 16;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int frag_n = n0 + warp_n * (16 * 2) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8;
            const int m_loc = m_loc0 + r, gn = frag_n + c;
            if (m_loc < nvalid && gn + 7 < N) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                float vals[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q)
                    vals[q] = (float)scratch[r * 16 + c + q] * x * bf2f(ws[gn + q]) * ew;
                u16 packed[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) packed[q] = f2bf(vals[q]);
                *reinterpret_cast<int4*>(out_pair + (long long)orig * N + gn) =
                    *reinterpret_cast<const int4*>(packed);
            } else if (m_loc < nvalid) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                for (int q = 0; q < 8; ++q) {
                    const int n = gn + q;
                    if (n < N)
                        out_pair[(long long)orig * N + n] =
                            f2bf((float)scratch[r * 16 + c + q] * x * bf2f(ws[n]) * ew);
                }
            }
            __syncwarp();
        }
    }
}

template <bool IS_DOWN>
__global__ void __launch_bounds__(M64_THREADS)
q35_moe_gemm_group_kernel64_packed(const signed char* __restrict__ A, const int* __restrict__ pair_orig,
                                   const int* __restrict__ tile_expert, const int* __restrict__ tile_pos0,
                                   const int* __restrict__ tile_nvalid,
                                   const signed char* const* __restrict__ w_ptrs_packed,
                                   const u16* const* __restrict__ ws_ptrs, const float* __restrict__ xs,
                                   const float* __restrict__ extra_w, u16* __restrict__ out_pair,
                                   int N, int K, int tile_off) {
    constexpr int A_LI = M64_BM * M64_SEGS / M64_THREADS;  // 1
    constexpr int B_LI = M64_BN * M64_SEGS / M64_THREADS;  // 4
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / M64_WN, warp_n = warp % M64_WN;
    const int tile = blockIdx.y + tile_off;
    const int n_tile = blockIdx.x;
    const int n0 = n_tile * M64_BN;
    const int e = tile_expert[tile];
    const int pos0 = tile_pos0[tile];
    const int nvalid = tile_nvalid[tile];
    const signed char* Wp = w_ptrs_packed[e];
    const u16* ws = ws_ptrs[e];
    __shared__ __align__(16) signed char sAB[(M64_BM + M64_BN) * M64_LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + M64_BM * M64_LDS;
    QFragAcc acc[M64_WMF][M64_WNF];
    #pragma unroll
    for (int i = 0; i < M64_WMF; ++i)
        #pragma unroll
        for (int j = 0; j < M64_WNF; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    int a_rows = nvalid;
    if (a_rows > M64_BM) a_rows = M64_BM;
    const int nk = K / M64_BK;
    const signed char* w_tile0 = Wp + (long long)n_tile * nk * M64_BN * M64_BK;
    const int a_seg = tid % M64_SEGS, a_row0 = tid / M64_SEGS;
    int4 ra[A_LI], rb[B_LI];
    auto load_tile = [&](int kt) {
        const int k0 = kt * M64_BK + a_seg * 16;
        {
            const int r = a_row0;
            if (r < a_rows) {
                const int orig = pair_orig[pos0 + r];
                const long long arow = IS_DOWN ? (long long)orig : (long long)(orig >> 3);
                ra[0] = *reinterpret_cast<const int4*>(A + arow * K + k0);
            } else {
                ra[0] = make_int4(0, 0, 0, 0);
            }
        }
        const int4* bt = reinterpret_cast<const int4*>(w_tile0 + (long long)kt * M64_BN * M64_BK);
        #pragma unroll
        for (int it = 0; it < B_LI; ++it) rb[it] = bt[tid + it * M64_THREADS];
    };
    auto store_tile = [&]() {
        if (a_row0 < M64_BM) qstore_lds_i8(&sA[a_row0 * M64_LDS + a_seg * 16], ra[0]);
        #pragma unroll
        for (int it = 0; it < B_LI; ++it) {
            const int idx = tid + it * M64_THREADS;
            const int r = idx / M64_SEGS, seg = idx % M64_SEGS;
            qstore_lds_i8(&sB[r * M64_LDS + seg * 16], rb[it]);
        }
    };
    load_tile(0);
    store_tile();
    __syncthreads();
    for (int kt = 0; kt < nk; ++kt) {
        if (kt + 1 < nk) load_tile(kt + 1);
        #pragma unroll 2
        for (int ks = 0; ks < M64_SEGS; ++ks) {
            QFragA fa[M64_WMF];
            QFragB fb[M64_WNF];
            #pragma unroll
            for (int i = 0; i < M64_WMF; ++i) {
                const int row = warp_m * (16 * M64_WMF) + i * 16 + (lane & 15);
                qfill_i8(fa[i], *reinterpret_cast<const int2*>(sA + row * M64_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int j = 0; j < M64_WNF; ++j) {
                const int row = warp_n * (16 * M64_WNF) + j * 16 + (lane & 15);
                qfill_i8(fb[j], *reinterpret_cast<const int2*>(sB + row * M64_LDS + ks * 16 + (lane >> 4) * 8));
            }
            #pragma unroll
            for (int i = 0; i < M64_WMF; ++i)
                #pragma unroll
                for (int j = 0; j < M64_WNF; ++j) rocwmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
    }
    __syncthreads();
    int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
    #pragma unroll
    for (int i = 0; i < M64_WMF; ++i) {
        const int m_loc0 = warp_m * (16 * M64_WMF) + i * 16;
        #pragma unroll
        for (int j = 0; j < M64_WNF; ++j) {
            const int frag_n = n0 + warp_n * (16 * M64_WNF) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8;
            const int m_loc = m_loc0 + r, gn = frag_n + c;
            if (m_loc < nvalid && gn + 7 < N) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                float vals[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q)
                    vals[q] = (float)scratch[r * 16 + c + q] * x * bf2f(ws[gn + q]) * ew;
                u16 packed[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) packed[q] = f2bf(vals[q]);
                *reinterpret_cast<int4*>(out_pair + (long long)orig * N + gn) =
                    *reinterpret_cast<const int4*>(packed);
            } else if (m_loc < nvalid) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                for (int q = 0; q < 8; ++q) {
                    const int n = gn + q;
                    if (n < N)
                        out_pair[(long long)orig * N + n] =
                            f2bf((float)scratch[r * 16 + c + q] * x * bf2f(ws[n]) * ew);
                }
            }
            __syncwarp();
        }
    }
}

// P1 expert-major dynamic-fragment packed kernel:
// one block covers one (active expert, N-tile BN); BN=256 halves A re-reads across N tiles
// and makes each expert weight tile contiguous in packed [256][128] layout.
// Output tile is 128xBN = (128/16)*(BN/16) WMMA frags distributed over all warps;
// only ceil(nvalid/16) row fragments are computed (16-row granularity).
template <bool IS_DOWN, int THREADS = 512, int BN = 128, int CAP = 128>
__global__ void __launch_bounds__(THREADS)
q35_moe_gemm_expert_dyn_kernel(const signed char* __restrict__ A, const int* __restrict__ pair_orig,
                               const int* __restrict__ tile_expert, const int* __restrict__ tile_pos0,
                               const int* __restrict__ tile_nvalid,
                               const signed char* const* __restrict__ w_ptrs_packed,
                               const u16* const* __restrict__ ws_ptrs, const float* __restrict__ xs,
                               const float* __restrict__ extra_w, u16* __restrict__ out_pair,
                               int N, int K) {
    constexpr int LDS = 136, SEGS = 8;
    constexpr int CT = BN / 16;
    constexpr int NW = THREADS / 32;
    constexpr int WPF = (CAP / 16) * CT / NW;
    constexpr int ALI_RAW = (CAP * SEGS) / THREADS, ALI = ALI_RAW < 1 ? 1 : ALI_RAW;
    constexpr int BLI = (BN * SEGS) / THREADS;
    constexpr int NT_PER_PACK = 256 / BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_tile = blockIdx.x, tile = blockIdx.y;
    const int n0 = n_tile * BN;
    const int e = tile_expert[tile];
    const int pos0 = tile_pos0[tile];
    const int nvalid = tile_nvalid[tile];
    const signed char* Wp = w_ptrs_packed[e];
    const u16* ws = ws_ptrs[e];
    const int nk = K / 128;
    const long long kt_stride = (long long)M64_BN * M64_BK;  // 256*128
    const signed char* w_base = Wp + (long long)(n_tile / NT_PER_PACK) * nk * kt_stride +
                                (long long)((n_tile % NT_PER_PACK) * BN * M64_BK);
    __shared__ __align__(16) signed char sAB[(CAP + BN) * LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + CAP * LDS;
    const int a_seg = tid & 7, a_row0 = tid >> 3;
    for (int mo = 0; mo * CAP < nvalid; ++mo) {
        const int pos_m = pos0 + mo * CAP;
        int nvalid_m = nvalid - mo * CAP;
        if (nvalid_m > CAP) nvalid_m = CAP;
        const int R = (nvalid_m + 15) >> 4;
        const int F = R * CT;
        QFragAcc acc[WPF];
        #pragma unroll
        for (int t = 0; t < WPF; ++t) rocwmma::fill_fragment(acc[t], 0);
        int4 ra[ALI], rb[BLI];
        auto load_tile = [&](int kt) {
            const int k0 = kt * 128 + a_seg * 16;
            #pragma unroll
            for (int it = 0; it < ALI; ++it) {
                const int r = a_row0 + it * (THREADS / SEGS);
                if (r < CAP && r < nvalid_m) {
                    const int orig = pair_orig[pos_m + r];
                    const long long arow = IS_DOWN ? (long long)orig : (long long)(orig >> 3);
                    ra[it] = *reinterpret_cast<const int4*>(A + arow * K + k0);
                } else {
                    ra[it] = make_int4(0, 0, 0, 0);
                }
            }
            const int4* bt = reinterpret_cast<const int4*>(w_base + (long long)kt * kt_stride);
            #pragma unroll
            for (int it = 0; it < BLI; ++it) {
                const int idx = tid + it * THREADS;
                rb[it] = bt[idx];
            }
        };
        auto store_tile = [&]() {
            #pragma unroll
            for (int it = 0; it < ALI; ++it) {
                const int r = a_row0 + it * (THREADS / SEGS);
                if (r < CAP) qstore_lds_i8(&sA[r * LDS + a_seg * 16], ra[it]);
            }
            #pragma unroll
            for (int it = 0; it < BLI; ++it) {
                const int idx = tid + it * THREADS;
                const int br = idx / SEGS, bs = idx % SEGS;
                qstore_lds_i8(&sB[br * LDS + bs * 16], rb[it]);
            }
        };
        load_tile(0);
        store_tile();
        __syncthreads();
        for (int kt = 0; kt < nk; ++kt) {
            if (kt + 1 < nk) load_tile(kt + 1);
            #pragma unroll 2
            for (int ks = 0; ks < SEGS; ++ks) {
                #pragma unroll
                for (int t = 0; t < WPF; ++t) {
                    const int fi = warp + t * NW;
                    if (fi >= F) continue;
                    const int rt = fi / CT, ct = fi % CT;
                    QFragA fa;
                    QFragB fb;
                    const int arow = rt * 16 + (lane & 15);
                    const int brow = ct * 16 + (lane & 15);
                    qfill_i8(fa, *reinterpret_cast<const int2*>(sA + arow * LDS + ks * 16 + (lane >> 4) * 8));
                    qfill_i8(fb, *reinterpret_cast<const int2*>(sB + brow * LDS + ks * 16 + (lane >> 4) * 8));
                    rocwmma::mma_sync(acc[t], fa, fb, acc[t]);
                }
            }
            if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
        }
        __syncthreads();
        int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
        #pragma unroll
        for (int t = 0; t < WPF; ++t) {
            const int fi = warp + t * NW;
            if (fi >= F) continue;
            const int rt = fi / CT, ct = fi % CT;
            rocwmma::store_matrix_sync(scratch, acc[t], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8;
            const int m_loc = rt * 16 + r, gn = n0 + ct * 16 + c;
            if (m_loc < nvalid_m && gn + 7 < N) {
                const int orig = pair_orig[pos_m + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                float vals[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q)
                    vals[q] = (float)scratch[r * 16 + c + q] * x * bf2f(ws[gn + q]) * ew;
                u16 packed[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) packed[q] = f2bf(vals[q]);
                *reinterpret_cast<int4*>(out_pair + (long long)orig * N + gn) =
                    *reinterpret_cast<const int4*>(packed);
            } else if (m_loc < nvalid_m) {
                const int orig = pair_orig[pos_m + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                for (int q = 0; q < 8; ++q) {
                    const int n = gn + q;
                    if (n < N)
                        out_pair[(long long)orig * N + n] =
                            f2bf((float)scratch[r * 16 + c + q] * x * bf2f(ws[n]) * ew);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

// Device-side batch-decode routing (P = T*8 <= 128): one 256-thread block
// builds active-expert tiles + sorted pair list without any host sync, so the
// whole decode step is graph-capturable and the GPU stream never drains.
__global__ void __launch_bounds__(256)
q35_moe_route_batch_kernel(const int* __restrict__ topk_ids, int P, int E,
                           int* __restrict__ tile_expert, int* __restrict__ tile_pos0,
                           int* __restrict__ tile_nvalid, int* __restrict__ pair_orig,
                           int* __restrict__ tile_count) {
    __shared__ int cnt[256];
    __shared__ int wpos[256];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) atomicAdd(&cnt[topk_ids[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int n = 0, off = 0;
        for (int e = 0; e < E; ++e) {
            const int c = cnt[e];
            if (c > 0) {
                tile_expert[n] = e;
                tile_pos0[n] = off;
                tile_nvalid[n] = c;
                wpos[e] = off;
                off += c;
                ++n;
            }
        }
        *tile_count = n;
    }
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int e = topk_ids[p];
        const int pos = atomicAdd(&wpos[e], 1);
        pair_orig[pos] = p;
    }
}

// Persistent fixed-grid expert-major MoE kernel for small batch decode
// (graph-capturable: grid is constant, work list length read from device).
template <bool IS_DOWN, int THREADS = 256, int BN = 128, int CAP = 32>
__global__ void __launch_bounds__(THREADS)
q35_moe_gemm_expert_persist_kernel(const signed char* __restrict__ A,
                                   const int* __restrict__ pair_orig,
                                   const int* __restrict__ tile_expert,
                                   const int* __restrict__ tile_pos0,
                                   const int* __restrict__ tile_nvalid,
                                   const int* __restrict__ tile_count,
                                   const signed char* const* __restrict__ w_ptrs_packed,
                                   const u16* const* __restrict__ ws_ptrs,
                                   const float* __restrict__ xs,
                                   const float* __restrict__ extra_w,
                                   u16* __restrict__ out_pair, int N, int K) {
    constexpr int LDS = 136, SEGS = 8;
    constexpr int CT = BN / 16;
    constexpr int NW = THREADS / 32;
    constexpr int WPF = (CAP / 16) * CT / NW;
    constexpr int ALI_RAW = (CAP * SEGS) / THREADS;
    constexpr int ALI = ALI_RAW < 1 ? 1 : ALI_RAW;
    constexpr int BLI = (BN * SEGS) / THREADS;
    constexpr int NT_PER_PACK = 256 / BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nk = K / 128;
    const long long kt_stride = (long long)M64_BN * M64_BK;
    const int nt = N / BN;
    const int total = (*tile_count) * nt;
    __shared__ __align__(16) signed char sAB[(CAP + BN) * LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + CAP * LDS;
    const int a_seg = tid & 7, a_row0 = tid >> 3;
    for (int work = blockIdx.x; work < total; work += gridDim.x) {
        const int n_tile = work % nt;
        const int tile = work / nt;
        const int n0 = n_tile * BN;
        const int e = tile_expert[tile];
        const int pos0 = tile_pos0[tile];
        const int nvalid = tile_nvalid[tile];
        const signed char* Wp = w_ptrs_packed[e];
        const u16* ws = ws_ptrs[e];
        const signed char* w_base = Wp + (long long)(n_tile / NT_PER_PACK) * nk * kt_stride +
                                    (long long)((n_tile % NT_PER_PACK) * BN * M64_BK);
        for (int mo = 0; mo * CAP < nvalid; ++mo) {
            const int pos_m = pos0 + mo * CAP;
            int nvalid_m = nvalid - mo * CAP;
            if (nvalid_m > CAP) nvalid_m = CAP;
            const int R = (nvalid_m + 15) >> 4;
            const int F = R * CT;
            QFragAcc acc[WPF];
            #pragma unroll
            for (int t = 0; t < WPF; ++t) rocwmma::fill_fragment(acc[t], 0);
            int4 ra[ALI], rb[BLI];
            auto load_tile = [&](int kt) {
                const int k0 = kt * 128 + a_seg * 16;
                #pragma unroll
                for (int it = 0; it < ALI; ++it) {
                    const int r = a_row0 + it * (THREADS / SEGS);
                    if (r < CAP && r < nvalid_m) {
                        const int orig = pair_orig[pos_m + r];
                        const long long arow = IS_DOWN ? (long long)orig : (long long)(orig >> 3);
                        ra[it] = *reinterpret_cast<const int4*>(A + arow * K + k0);
                    } else {
                        ra[it] = make_int4(0, 0, 0, 0);
                    }
                }
                const int4* bt = reinterpret_cast<const int4*>(w_base + (long long)kt * kt_stride);
                #pragma unroll
                for (int it = 0; it < BLI; ++it) {
                    const int idx = tid + it * THREADS;
                    rb[it] = bt[idx];
                }
            };
            auto store_tile = [&]() {
                #pragma unroll
                for (int it = 0; it < ALI; ++it) {
                    const int r = a_row0 + it * (THREADS / SEGS);
                    if (r < CAP) qstore_lds_i8(&sA[r * LDS + a_seg * 16], ra[it]);
                }
                #pragma unroll
                for (int it = 0; it < BLI; ++it) {
                    const int idx = tid + it * THREADS;
                    const int br = idx / SEGS, bs = idx % SEGS;
                    qstore_lds_i8(&sB[br * LDS + bs * 16], rb[it]);
                }
            };
            load_tile(0);
            store_tile();
            __syncthreads();
            for (int kt = 0; kt < nk; ++kt) {
                if (kt + 1 < nk) load_tile(kt + 1);
                #pragma unroll 2
                for (int ks = 0; ks < SEGS; ++ks) {
                    #pragma unroll
                    for (int t = 0; t < WPF; ++t) {
                        const int fi = warp + t * NW;
                        if (fi >= F) continue;
                        const int rt = fi / CT, ct = fi % CT;
                        QFragA fa;
                        QFragB fb;
                        const int arow = rt * 16 + (lane & 15);
                        const int brow = ct * 16 + (lane & 15);
                        qfill_i8(fa, *reinterpret_cast<const int2*>(sA + arow * LDS + ks * 16 + (lane >> 4) * 8));
                        qfill_i8(fb, *reinterpret_cast<const int2*>(sB + brow * LDS + ks * 16 + (lane >> 4) * 8));
                        rocwmma::mma_sync(acc[t], fa, fb, acc[t]);
                    }
                }
                if (kt + 1 < nk) { __syncthreads(); store_tile(); __syncthreads(); }
            }
            __syncthreads();
            int32_t* scratch = reinterpret_cast<int32_t*>(sAB) + warp * 256;
            #pragma unroll
            for (int t = 0; t < WPF; ++t) {
                const int fi = warp + t * NW;
                if (fi >= F) continue;
                const int rt = fi / CT, ct = fi % CT;
                rocwmma::store_matrix_sync(scratch, acc[t], 16, rocwmma::mem_row_major);
                __syncwarp();
                const int r = lane >> 1, c = (lane & 1) * 8;
                const int m_loc = rt * 16 + r, gn = n0 + ct * 16 + c;
                if (m_loc < nvalid_m && gn + 7 < N) {
                    const int orig = pair_orig[pos_m + m_loc];
                    const int tok = orig >> 3;
                    const float x = IS_DOWN ? xs[orig] : xs[tok];
                    const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                    float vals[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q)
                        vals[q] = (float)scratch[r * 16 + c + q] * x * bf2f(ws[gn + q]) * ew;
                    u16 packed[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) packed[q] = f2bf(vals[q]);
                    *reinterpret_cast<int4*>(out_pair + (long long)orig * N + gn) =
                        *reinterpret_cast<const int4*>(packed);
                } else if (m_loc < nvalid_m) {
                    const int orig = pair_orig[pos_m + m_loc];
                    const int tok = orig >> 3;
                    const float x = IS_DOWN ? xs[orig] : xs[tok];
                    const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                    for (int q = 0; q < 8; ++q) {
                        const int n = gn + q;
                        if (n < N)
                            out_pair[(long long)orig * N + n] =
                                f2bf((float)scratch[r * 16 + c + q] * x * bf2f(ws[n]) * ew);
                    }
                }
                __syncwarp();
            }
            __syncthreads();
        }
    }
}

// P1 gate/up grouped WMMA GEMM: grid dim3(N/256, total_tiles), template-free twin of dense kernel.
template <bool IS_DOWN>
__global__ void __launch_bounds__(Q_THREADS)
q35_moe_gemm_group_kernel(const signed char* __restrict__ A, const int* __restrict__ pair_orig,
                          const int* __restrict__ tile_expert, const int* __restrict__ tile_pos0,
                          const int* __restrict__ tile_nvalid,
                          const signed char* const* __restrict__ w_ptrs,
                          const u16* const* __restrict__ ws_ptrs, const float* __restrict__ xs,
                          const float* __restrict__ extra_w, u16* __restrict__ out_pair,
                          int N, int K) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp / Q_WN, warp_n = warp % Q_WN;
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * Q_BN;
    const int e = tile_expert[tile];
    const int pos0 = tile_pos0[tile];
    const int nvalid = tile_nvalid[tile];
    const signed char* W = w_ptrs[e];
    const u16* ws = ws_ptrs[e];
    __shared__ __align__(16) signed char sAB[(Q_BM + Q_BN) * Q_LDS];
    signed char* sA = sAB;
    signed char* sB = sAB + Q_BM * Q_LDS;
    QFragAcc acc[Q_WMF][Q_WNF];
    #pragma unroll
    for (int i = 0; i < Q_WMF; ++i)
        #pragma unroll
        for (int j = 0; j < Q_WNF; ++j) rocwmma::fill_fragment(acc[i][j], 0);
    int a_rows = nvalid;
    if (a_rows > Q_BM) a_rows = Q_BM;
    int b_rows = N - n0;
    if (b_rows > Q_BN) b_rows = Q_BN;
    if (b_rows < 0) b_rows = 0;
    const int nk = K / Q_BK;
    const signed char* w_base = W + (long long)n0 * K;
    const int lds_seg = tid % Q_SEGS, lds_row0 = tid / Q_SEGS;
    int4 ra[Q_LI], rb[Q_LI];
    auto load_tile = [&](int kt) {
        const int k0 = kt * Q_BK + lds_seg * 16;
        #pragma unroll
        for (int it = 0; it < Q_LI; ++it) {
            const int r = lds_row0 + it * (Q_THREADS / Q_SEGS);
            if (r < a_rows) {
                const int orig = pair_orig[pos0 + r];
                const long long arow = IS_DOWN ? (long long)orig : (long long)(orig >> 3);
                ra[it] = *reinterpret_cast<const int4*>(A + arow * K + k0);
            } else {
                ra[it] = make_int4(0, 0, 0, 0);
            }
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
        const int m_loc0 = warp_m * (16 * Q_WMF) + i * 16;
        #pragma unroll
        for (int j = 0; j < Q_WNF; ++j) {
            const int frag_n = n0 + warp_n * (16 * Q_WNF) + j * 16;
            rocwmma::store_matrix_sync(scratch, acc[i][j], 16, rocwmma::mem_row_major);
            __syncwarp();
            const int r = lane >> 1, c = (lane & 1) * 8;
            const int m_loc = m_loc0 + r, gn = frag_n + c;
            if (m_loc < nvalid && gn + 7 < N) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                float vals[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q)
                    vals[q] = (float)scratch[r * 16 + c + q] * x * bf2f(ws[gn + q]) * ew;
                u16 packed[8];
                #pragma unroll
                for (int q = 0; q < 8; ++q) packed[q] = f2bf(vals[q]);
                *reinterpret_cast<int4*>(out_pair + (long long)orig * N + gn) =
                    *reinterpret_cast<const int4*>(packed);
            } else if (m_loc < nvalid) {
                const int orig = pair_orig[pos0 + m_loc];
                const int tok = orig >> 3;
                const float x = IS_DOWN ? xs[orig] : xs[tok];
                const float ew = IS_DOWN ? extra_w[orig] : 1.0f;
                for (int q = 0; q < 8; ++q) {
                    const int n = gn + q;
                    if (n < N)
                        out_pair[(long long)orig * N + n] =
                            f2bf((float)scratch[r * 16 + c + q] * x * bf2f(ws[n]) * ew);
                }
            }
            __syncwarp();
        }
    }
}

// silu(gate) * up rounded to bf16, then per-pair quant int8 across I=512 (P1 prefill).
__global__ void __launch_bounds__(256)
q35_silu_mul_quant_kernel(const u16* __restrict__ gate, const u16* __restrict__ up,
                          signed char* __restrict__ inter_q, float* __restrict__ inter_s, int P, int I) {
    const int row = blockIdx.x;
    if (row >= P) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* gr = gate + (long long)row * I;
    const u16* ur = up + (long long)row * I;
    signed char* qr = inter_q + (long long)row * I;
    float v0 = 0.0f, v1 = 0.0f;
    if (tid < I / 2) {
        const float g0 = bf2f(gr[tid]), u0 = bf2f(ur[tid]);
        const float s0 = g0 / (1.0f + expf(-g0));
        v0 = bf2f(f2bf(s0 * u0));
        const int i1 = tid + I / 2;
        const float g1 = bf2f(gr[i1]), u1 = bf2f(ur[i1]);
        const float s1 = g1 / (1.0f + expf(-g1));
        v1 = bf2f(f2bf(s1 * u1));
    }
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = block_reduce_max(amax, sh);
    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 127.0f);
    const float inv = 1.0f / scale;
    if (tid == 0) inter_s[row] = scale;
    if (tid < I / 2) {
        qr[tid] = (signed char)fminf(fmaxf(round_away(v0 * inv), -127.0f), 127.0f);
        qr[tid + I / 2] = (signed char)fminf(fmaxf(round_away(v1 * inv), -127.0f), 127.0f);
    }
}

__global__ void q35_moe_combine_kernel(const u16* __restrict__ down_pair, u16* __restrict__ out,
                                       int T, int H, int TOPK) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    if (d0 >= H) return;
    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < TOPK; ++s) {
        const u16* p = down_pair + (long long)(t * TOPK + s) * H + d0;
        float v[8];
        ld8_bf16_a8(p, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += v[i];
    }
    st8_bf16(out + (long long)t * H + d0, sum);
}

__global__ void q35_add_scaled_shared_kernel(const u16* __restrict__ routed, const u16* __restrict__ shared,
                                             const u16* __restrict__ gate_logit, u16* __restrict__ out,
                                             int T, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    if (d0 >= K) return;
    const float sig = 1.0f / (1.0f + expf(-bf2f(gate_logit[t])));
    float rv[8], sv[8], ov[8];
    ld8_bf16_a8(routed + (long long)t * K + d0, rv);
    ld8_bf16_a8(shared + (long long)t * K + d0, sv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float scaled = bf2f(f2bf(sig * sv[i]));
        ov[i] = rv[i] + scaled;
    }
    st8_bf16(out + (long long)t * K + d0, ov);
}
