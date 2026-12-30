// GatedDeltaNet and full-attention kernels for Qwen3.5-35B-A3B.

// ---------------- causal depthwise conv1d + SiLU (width 4) ----------------
__global__ void q35_conv1d_kernel(const u16* __restrict__ qkv_in, const float* __restrict__ w,
                                  u16* __restrict__ conv_state, u16* __restrict__ mix, int T, int C) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float s0 = bf2f(conv_state[c * 3 + 0]);
    float s1 = bf2f(conv_state[c * 3 + 1]);
    float s2 = bf2f(conv_state[c * 3 + 2]);
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float x = bf2f(qkv_in[(long long)t * C + c]);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float sv = y / (1.0f + expf(-y));
        mix[(long long)t * C + c] = f2bf(sv);
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[c * 3 + 0] = f2bf(s0);
    conv_state[c * 3 + 1] = f2bf(s1);
    conv_state[c * 3 + 2] = f2bf(s2);
}

// prefill conv1d: parallel over token chunks (64 tokens/chunk), out-of-place in/out
__global__ void __launch_bounds__(256)
q35_conv1d_prefill_kernel(const u16* __restrict__ qkv_in, const float* __restrict__ w,
                          u16* __restrict__ conv_state, u16* __restrict__ mix_out, int T, int C) {
    const int CH = 64;
    const int t0 = blockIdx.x * CH;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (c >= C || t0 >= T) return;
    int t1 = t0 + CH;
    if (t1 > T) t1 = T;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (t0 >= 3) {
        s0 = bf2f(qkv_in[(long long)(t0 - 3) * C + c]);
        s1 = bf2f(qkv_in[(long long)(t0 - 2) * C + c]);
        s2 = bf2f(qkv_in[(long long)(t0 - 1) * C + c]);
    } else if (t0 == 2) {
        s1 = bf2f(qkv_in[(long long)0 * C + c]);
        s2 = bf2f(qkv_in[(long long)1 * C + c]);
    } else if (t0 == 1) {
        s2 = bf2f(qkv_in[(long long)0 * C + c]);
    }
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = t0; t < t1; ++t) {
        const float x = bf2f(qkv_in[(long long)t * C + c]);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float sv = y / (1.0f + expf(-y));
        mix_out[(long long)t * C + c] = f2bf(sv);
        s0 = s1; s1 = s2; s2 = x;
    }
    if (t1 == T) {
        conv_state[c * 3 + 0] = f2bf(s0);
        conv_state[c * 3 + 1] = f2bf(s1);
        conv_state[c * 3 + 2] = f2bf(s2);
    }
}

// ---------------- GDN prepare: l2norm q/k + gating scalars ----------------
__global__ void __launch_bounds__(256)
q35_gdn_prep_kernel(const u16* __restrict__ mix, const float* __restrict__ a_log,
                    const float* __restrict__ dt_bias, const u16* __restrict__ a_raw,
                    const u16* __restrict__ b_raw, float* __restrict__ qn, float* __restrict__ kn,
                    float* __restrict__ g_arr, float* __restrict__ beta_arr, int T, float scale) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int group = tid >> 4, lane16 = tid & 15;  // group 0..15 = q/k head
    const int h = group;
    const u16* mq = mix + (long long)t * 8192;
    float qv[8], kv[8];
    float sq = 0.0f, sk = 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane16 + m * 16;
        qv[m] = bf2f(mq[h * 128 + d]);
        kv[m] = bf2f(mq[2048 + h * 128 + d]);
        sq += qv[m] * qv[m];
        sk += kv[m] * kv[m];
    }
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
        sq += __shfl_xor(sq, off, 32);
        sk += __shfl_xor(sk, off, 32);
    }
    const float invq = rsqrtf(sq + 1e-6f) * scale;
    const float invk = rsqrtf(sk + 1e-6f);
    float* qout = qn + (long long)t * 2048;
    float* kout = kn + (long long)t * 2048;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = lane16 + m * 16;
        qout[h * 128 + d] = qv[m] * invq;
        kout[h * 128 + d] = kv[m] * invk;
    }
    if (tid < 32) {
        const float av = bf2f(a_raw[(long long)t * 32 + tid]) + dt_bias[tid];
        const float sp = av <= 20.0f ? log1pf(expf(av)) : av;
        const float g = -expf(a_log[tid]) * sp;
        g_arr[(long long)t * 32 + tid] = expf(g);  // store decay directly (P3)
        const float bv = bf2f(b_raw[(long long)t * 32 + tid]);
        const float sig = 1.0f / (1.0f + expf(-bv));
        beta_arr[(long long)t * 32 + tid] = bf2f(f2bf(sig));
    }
}

// ---------------- GDN recurrence (P3: 8 vtiles x 8 kchunks, decay precomputed, no shared/sync) ----------------
// grid 256 blocks = hv*8 + vtile; block 128 threads = 16 V rows x 8 K chunks of 16.
__global__ void __launch_bounds__(128)
q35_gdn_recur_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                     const u16* __restrict__ mix, const float* __restrict__ decay_arr,
                     const float* __restrict__ beta_arr, float* __restrict__ state,
                     u16* __restrict__ o_out, int T) {
    const int hv = blockIdx.x >> 3, vtile = blockIdx.x & 7;
    const int tid = threadIdx.x, r = tid >> 3, j = tid & 7;
    const int row = vtile * 16 + r;
    const int k0 = j * 16;
    const int hq = hv >> 1;
    float s[16];
    float* sp = state + (((long long)hv * 128 + row) * 128) + k0;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float4 s4 = *reinterpret_cast<const float4*>(sp + m * 4);
        s[4 * m] = s4.x; s[4 * m + 1] = s4.y; s[4 * m + 2] = s4.z; s[4 * m + 3] = s4.w;
    }
    for (int t = 0; t < T; ++t) {
        const float* qbase = qn + (long long)t * 2048 + hq * 128 + k0;
        const float* kbase = kn + (long long)t * 2048 + hq * 128 + k0;
        float qv[16], kv[16];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 q4 = *reinterpret_cast<const float4*>(qbase + m * 4);
            const float4 k4 = *reinterpret_cast<const float4*>(kbase + m * 4);
            qv[4 * m] = q4.x; qv[4 * m + 1] = q4.y; qv[4 * m + 2] = q4.z; qv[4 * m + 3] = q4.w;
            kv[4 * m] = k4.x; kv[4 * m + 1] = k4.y; kv[4 * m + 2] = k4.z; kv[4 * m + 3] = k4.w;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int m = 0; m < 16; ++m) dot = fmaf(s[m], kv[m], dot);
        dot += __shfl_xor(dot, 1, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 4, 32);
        const float decay = decay_arr[(long long)t * 32 + hv];
        const float beta = beta_arr[(long long)t * 32 + hv];
        const float vraw = bf2f(mix[(long long)t * 8192 + 4096 + hv * 128 + row]);
        const float bv = (vraw - decay * dot) * beta;
        #pragma unroll
        for (int m = 0; m < 16; ++m) s[m] = fmaf(s[m], decay, kv[m] * bv);
        float ov = 0.0f;
        #pragma unroll
        for (int m = 0; m < 16; ++m) ov = fmaf(s[m], qv[m], ov);
        ov += __shfl_xor(ov, 1, 32);
        ov += __shfl_xor(ov, 2, 32);
        ov += __shfl_xor(ov, 4, 32);
        if (j == 0) o_out[(long long)t * 4096 + hv * 128 + row] = f2bf(ov);
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        *reinterpret_cast<float4*>(sp + m * 4) = make_float4(s[4 * m], s[4 * m + 1], s[4 * m + 2], s[4 * m + 3]);
}

// ---------------- GDN gated RMSNorm (per head over V=128) ----------------
__global__ void __launch_bounds__(256)
q35_rmsnorm_gated_kernel(const u16* __restrict__ o, const u16* __restrict__ z,
                         const float* __restrict__ w, u16* __restrict__ out,
                         int T, int HV, int V, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int task = blockIdx.x * 8 + warp;
    const int total = T * HV;
    if (task >= total) return;
    const int t = task / HV, hv = task % HV;
    const long long base = (long long)t * 4096 + hv * V;
    float ov[4], zv[4];
    float sq = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        ov[m] = bf2f(o[base + lane + 32 * m]);
        zv[m] = bf2f(z[base + lane + 32 * m]);
        sq += ov[m] * ov[m];
    }
    sq = warp_reduce_sum(sq);
    const float rms = rsqrtf(sq / (float)V + eps);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int d = lane + 32 * m;
        const float x = ov[m] * rms * w[d];
        const float silu = bf2f(f2bf(zv[m] / (1.0f + expf(-zv[m]))));
        out[base + d] = f2bf(x * silu);
    }
}

// ---------------- full attention prep (q/k GemmaRMSNorm + partial RoPE + gate + KV append) ----------------
// Tasks: q tasks T*16, k tasks T*2, v copy tasks T*2. One warp per task; block 256 (8 warps).
__global__ void __launch_bounds__(256)
q35_attn_prep_kernel(const u16* __restrict__ qraw, const u16* __restrict__ kraw,
                     const u16* __restrict__ vraw, const float* __restrict__ q_w,
                     const float* __restrict__ k_w, const float* __restrict__ inv_freq,
                     u16* __restrict__ q_out, u16* __restrict__ gate_out,
                     u16* __restrict__ k_cache, u16* __restrict__ v_cache,
                     u16* __restrict__ vT_cache,
                     int T, int pos_offset, int max_seq, int ntiles) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ti = blockIdx.x * 8 + warp;
    const int nq = T * 16, nk = T * 2, nv = T * 2;
    if (ti >= nq + nk + nv) return;
    if (ti < nq) {
        const int t = ti / 16, h = ti % 16;
        const int pos = pos_offset + t;
        const u16* base = qraw + (long long)t * 8192 + h * 512;
        const float c = cosf((float)pos * inv_freq[lane]);
        const float sn = sinf((float)pos * inv_freq[lane]);
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            xv[m] = bf2f(base[d]);
            sq += xv[m] * xv[m];
            gate_out[(long long)t * 4096 + h * 256 + d] = base[256 + d];
        }
        sq = warp_reduce_sum(sq);
        const float rms = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);
        float yv[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            yv[m] = xv[m] * rms * q_w[d];
        }
        const float a = yv[0], b = yv[1];
        yv[0] = a * c - b * sn;
        yv[1] = b * c + a * sn;
        u16* dst = q_out + (long long)t * 4096 + h * 256;
        #pragma unroll
        for (int m = 0; m < 8; ++m) dst[lane + 32 * m] = f2bf(yv[m]);
    } else if (ti < nq + nk) {
        const int tk = ti - nq;
        const int t = tk / 2, kvh = tk % 2;
        const int pos = pos_offset + t;
        const u16* base = kraw + (long long)t * 512 + kvh * 256;
        const float c = cosf((float)pos * inv_freq[lane]);
        const float sn = sinf((float)pos * inv_freq[lane]);
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            xv[m] = bf2f(base[d]);
            sq += xv[m] * xv[m];
        }
        sq = warp_reduce_sum(sq);
        const float rms = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);
        float yv[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            yv[m] = xv[m] * rms * k_w[d];
        }
        const float a = yv[0], b = yv[1];
        yv[0] = a * c - b * sn;
        yv[1] = b * c + a * sn;
        u16* dst = k_cache + ((long long)kvh * max_seq + pos) * 256;
        #pragma unroll
        for (int m = 0; m < 8; ++m) dst[lane + 32 * m] = f2bf(yv[m]);
    } else {
        const int tv = ti - nq - nk;
        const int t = tv / 2, kvh = tv % 2;
        const int pos = pos_offset + t;
        const u16* src = vraw + (long long)t * 512 + kvh * 256;
        u16* dst = v_cache + ((long long)kvh * max_seq + pos) * 256;
        // write both row-major V cache (decode) and tiled-transposed V cache (prefill WMMA PV)
        const int tile = pos >> 5, key = pos & 31;
        u16* tdst = vT_cache + ((long long)kvh * ntiles + tile) * 8192 + key;
        for (int c = lane * 8; c < 256; c += 32 * 8) {
            const int2 lo = *reinterpret_cast<const int2*>(src + c);
            const int2 hi = *reinterpret_cast<const int2*>(src + c + 4);
            int2* d2 = reinterpret_cast<int2*>(dst + c);
            d2[0] = lo; d2[1] = hi;
            const unsigned short vv[8] = {
                (unsigned short)(lo.x & 0xffff), (unsigned short)(lo.x >> 16),
                (unsigned short)(lo.y & 0xffff), (unsigned short)(lo.y >> 16),
                (unsigned short)(hi.x & 0xffff), (unsigned short)(hi.x >> 16),
                (unsigned short)(hi.y & 0xffff), (unsigned short)(hi.y >> 16)};
            #pragma unroll
            for (int m = 0; m < 8; ++m) tdst[(c + m) * 32] = vv[m];
        }
    }
}

// ---------------- full attention prefill (causal GQA flash, head_dim=256) ----------------
// WMMA bf16 flash attention: block = (32 query rows, one q head), BK=32 keys/tile.
// QK^T via 16x16x16 WMMA (warps 0..3), row softmax, PV via WMMA into register O fragments
// (all 8 warps: 2 row-tiles x 4 col-groups x 64 dims).  Shared ~62KB.
constexpr int ATTN_ROWS = 32;
constexpr int ATTN_THREADS = 256;
constexpr int ASQ = 272;    // padded row stride (bank-friendly, 32B aligned rows)
constexpr int ASVT = 40;    // V^T [256 dims][32 keys] padded stride
constexpr int ASP = 32;     // P [32 rows][32 keys]
__global__ void __launch_bounds__(ATTN_THREADS)
q35_attn_prefill_kernel(const u16* __restrict__ q, const u16* __restrict__ k_cache,
                        const u16* __restrict__ vT_cache, u16* __restrict__ out,
                        int T, int pos_offset, int max_seq) {
    const int h = blockIdx.y;
    const int r0 = blockIdx.x * ATTN_ROWS;
    const int kvh = h >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p = lane >> 4, n16 = lane & 15;
    __shared__ __align__(32) u16 sQ[ATTN_ROWS * ASQ];
    __shared__ __align__(32) u16 sK[32 * ASQ];
    __shared__ __align__(32) u16 sVT[256 * ASVT];
    __shared__ __align__(32) u16 sP[ATTN_ROWS * ASP];
    __shared__ float sS[ATTN_ROWS * 32];
    __shared__ float sM[ATTN_ROWS], sL[ATTN_ROWS], sAlpha[ATTN_ROWS];
    const bool splitk = (T >= 256);
    // load Q tile [32][256] (long-T split-K path reads Q directly from global)
    if (!splitk) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * ATTN_THREADS;
            const int r = idx >> 5, seg = idx & 31;
            const int row = r0 + r;
            u16* dst = &sQ[r * ASQ + seg * 8];
            if (row < T) cp8_bf16_a8(dst, q + ((long long)row * 16 + h) * 256 + seg * 8);
            else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = 0;
            }
        }
    }
    if (tid < ATTN_ROWS) { sM[tid] = -1e30f; sL[tid] = 0.0f; }
    const int rowtile = warp >> 2;   // PV row tile 0/1
    const int colgrp = warp & 3;     // PV col group 0..3 (64 dims each)
    v8f_q accO[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) accO[j] = q_v8f_zero();
    const int rmax = (r0 + ATTN_ROWS - 1 < T) ? (r0 + ATTN_ROWS - 1) : (T - 1);
    const int tile_end = (pos_offset + rmax) >> 5;
    const int kend = pos_offset + T;
    __syncthreads();
    for (int kt = 0; kt <= tile_end; ++kt) {
        const int pos0 = kt * 32;
        // K tile [32 keys][256 dims]
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * ATTN_THREADS;
            const int kk = idx >> 5, seg = idx & 31;
            const int pos = pos0 + kk;
            u16* skd = &sK[kk * ASQ + seg * 8];
            if (pos < kend) cp8_bf16_a8(skd, k_cache + ((long long)kvh * max_seq + pos) * 256 + seg * 8);
            else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) skd[i] = 0;
            }
        }
        // V tile copied from pre-transposed tiled cache [kvh][tile][256 dims][32 keys]
        const int ntiles = (max_seq + 31) >> 5;
        const u16* vt_tile = vT_cache + ((long long)kvh * ntiles + kt) * 8192;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * ATTN_THREADS;
            const int d = idx >> 2, kseg = (idx & 3) * 8;
            cp8_bf16_a8(&sVT[d * ASVT + kseg], vt_tile + d * 32 + kseg);
        }
        __syncthreads();
        // QK^T: short T uses 4-warp path (shared Q); long T uses 8-warp split-K with sS2 in sQ memory
        if (!splitk) {
            if (warp < 4) {
                const int mt = warp >> 1, nt = warp & 1;
                v8f_q accS = q_v8f_zero();
                #pragma unroll 4
                for (int ks = 0; ks < 16; ++ks) {
                    const int koff = ks * 16;
                    v16bf_q fa = q_load_frag_bf16(&sQ[(mt * 16 + n16) * ASQ + koff]);
                    v16bf_q fb = q_load_frag_bf16(&sK[(nt * 16 + n16) * ASQ + koff]);
                    accS = q_wmma_bf16(fa, fb, accS);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rr = mt * 16 + p + 2 * e;
                    const int cc = nt * 16 + n16;
                    sS[rr * 32 + cc] = accS[e];
                }
            }
        } else {
            float* sS2 = reinterpret_cast<float*>(sQ);
            const int tile = warp & 3, khalf = warp >> 2;
            const int mt = tile >> 1, nt = tile & 1;
            const int qrow = r0 + mt * 16 + n16;
            const u16* qsrc = q + ((long long)(qrow < T ? qrow : T - 1) * 16 + h) * 256;
            v8f_q accS = q_v8f_zero();
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int koff = (khalf * 8 + ks) * 16;
                v16bf_q fa = q_load_frag_bf16(qsrc + koff);
                v16bf_q fb = q_load_frag_bf16(&sK[(nt * 16 + n16) * ASQ + koff]);
                accS = q_wmma_bf16(fa, fb, accS);
            }
            float* dst = (khalf == 0) ? sS : sS2;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = mt * 16 + p + 2 * e;
                const int cc = nt * 16 + n16;
                dst[rr * 32 + cc] = accS[e];
            }
        }
        __syncthreads();
        // online softmax: each warp handles 4 rows, lane = key within tile
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rr = warp * 4 + it;
            const int pos = pos0 + lane;
            const bool valid = (pos < kend) && (pos <= pos_offset + r0 + rr);
            float sc = (splitk ? sS[rr * 32 + lane] + reinterpret_cast<float*>(sQ)[rr * 32 + lane]
                               : sS[rr * 32 + lane]) * 0.0625f;
            if (!valid) sc = -1e30f;
            const float tmax = warp_reduce_max(sc);
            const float old_m = sM[rr];
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = __expf(old_m - new_m);
            const float pv = valid ? __expf(sc - new_m) : 0.0f;
            const float psum = warp_reduce_sum(pv);
            if (lane == 0) {
                sAlpha[rr] = alpha;
                sM[rr] = new_m;
                sL[rr] = sL[rr] * alpha + psum;
            }
            sP[rr * ASP + lane] = f2bf(pv);
        }
        __syncthreads();
        // rescale running O by alpha per row
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rl = rowtile * 16 + p + 2 * e;
                accO[j][e] *= sAlpha[rl];
            }
        }
        // PV: all 8 warps, K=32 keys -> 2 WMMA steps
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            v16bf_q fa = q_load_frag_bf16(&sP[(rowtile * 16 + n16) * ASP + ks * 16]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = colgrp * 64 + j * 16 + n16;
                v16bf_q fb = q_load_frag_bf16(&sVT[d * ASVT + ks * 16]);
                accO[j] = q_wmma_bf16(fa, fb, accO[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = colgrp * 64 + j * 16 + n16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rl = rowtile * 16 + p + 2 * e;
            const int rg = r0 + rl;
            if (rg < T)
                out[((long long)rg * 16 + h) * 256 + d] = f2bf(accO[j][e] / sL[rl]);
        }
    }
}

// ---------------- full attention decode (one query token, ctx = kv_len) ----------------
__global__ void __launch_bounds__(256)
q35_attn_decode_kernel(const u16* __restrict__ q, const u16* __restrict__ k_cache,
                       const u16* __restrict__ v_cache, u16* __restrict__ out,
                       int kv_len, int max_seq) {
    const int h = blockIdx.x;
    const int kvh = h >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sm[8], sl[8], so[8 * 256];
    float qr[8], o[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        qr[m] = bf2f(q[h * 256 + lane + 32 * m]);
        o[m] = 0.0f;
    }
    float mr = -1e30f, lr = 0.0f;
    for (int j = warp; j < kv_len; j += 8) {
        const long long off = ((long long)kvh * max_seq + j) * 256;
        float sc = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) sc = fmaf(qr[m], bf2f(k_cache[off + lane + 32 * m]), sc);
        sc = warp_reduce_sum(sc) * 0.0625f;
        const float mn = fmaxf(mr, sc);
        const float alpha = expf(mr - mn);
        const float p = expf(sc - mn);
        lr = lr * alpha + p;
        mr = mn;
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            o[m] = o[m] * alpha + p * bf2f(v_cache[off + lane + 32 * m]);
    }
    if (lane == 0) { sm[warp] = mr; sl[warp] = lr; }
    #pragma unroll
    for (int m = 0; m < 8; ++m) so[warp * 256 + lane + 32 * m] = o[m];
    __syncthreads();
    if (warp == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, sm[w]);
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gl += sl[w] * expf(sm[w] - gm);
        const float inv = 1.0f / gl;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += so[w * 256 + d] * expf(sm[w] - gm);
            out[h * 256 + d] = f2bf(acc * inv);
        }
    }
}

// ---------------- batch decode state-resolving kernels (graph-capturable) ----------------
// Slots/positions are read from pinned per-row arrays updated before each launch
// or graph replay, so no request-specific pointers are baked into kernels.
__global__ void __launch_bounds__(256)
q35_conv1d_batch_kernel(const u16* __restrict__ qkv_in, const float* __restrict__ w,
                        u16* __restrict__ conv_base, long long conv_stride,
                        const int* __restrict__ slot_arr, u16* __restrict__ mix, int C) {
    const int row = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const int slot = slot_arr[row];
    u16* conv_state = reinterpret_cast<u16*>(reinterpret_cast<char*>(conv_base) + (long long)slot * conv_stride);
    const u16* qin = qkv_in + (long long)row * C;
    u16* mout = mix + (long long)row * C;
    float s0 = bf2f(conv_state[c * 3 + 0]);
    float s1 = bf2f(conv_state[c * 3 + 1]);
    float s2 = bf2f(conv_state[c * 3 + 2]);
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const float x = bf2f(qin[c]);
    const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    const float sv = y / (1.0f + expf(-y));
    mout[c] = f2bf(sv);
    conv_state[c * 3 + 0] = f2bf(s1);
    conv_state[c * 3 + 1] = f2bf(s2);
    conv_state[c * 3 + 2] = f2bf(x);
}

__global__ void __launch_bounds__(128)
q35_gdn_recur_batch_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                           const u16* __restrict__ mix, const float* __restrict__ decay_arr,
                           const float* __restrict__ beta_arr, float* __restrict__ gdn_base,
                           long long gdn_stride, const int* __restrict__ slot_arr,
                           u16* __restrict__ o_out) {
    const int row = blockIdx.y;
    const int hv = blockIdx.x >> 3, vtile = blockIdx.x & 7;
    const int tid = threadIdx.x, r = tid >> 3, j = tid & 7;
    const int vrow = vtile * 16 + r;
    const int k0 = j * 16;
    const int hq = hv >> 1;
    const int slot = slot_arr[row];
    float* state = reinterpret_cast<float*>(reinterpret_cast<char*>(gdn_base) + (long long)slot * gdn_stride);
    float* sp = state + (((long long)hv * 128 + vrow) * 128) + k0;
    float s[16];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float4 s4 = *reinterpret_cast<const float4*>(sp + m * 4);
        s[4 * m] = s4.x; s[4 * m + 1] = s4.y; s[4 * m + 2] = s4.z; s[4 * m + 3] = s4.w;
    }
    const float* qbase = qn + (long long)row * 2048 + hq * 128 + k0;
    const float* kbase = kn + (long long)row * 2048 + hq * 128 + k0;
    float qv[16], kv[16];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float4 q4 = *reinterpret_cast<const float4*>(qbase + m * 4);
        const float4 k4 = *reinterpret_cast<const float4*>(kbase + m * 4);
        qv[4 * m] = q4.x; qv[4 * m + 1] = q4.y; qv[4 * m + 2] = q4.z; qv[4 * m + 3] = q4.w;
        kv[4 * m] = k4.x; kv[4 * m + 1] = k4.y; kv[4 * m + 2] = k4.z; kv[4 * m + 3] = k4.w;
    }
    float dot = 0.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) dot = fmaf(s[m], kv[m], dot);
    dot += __shfl_xor(dot, 1, 32);
    dot += __shfl_xor(dot, 2, 32);
    dot += __shfl_xor(dot, 4, 32);
    const float decay = decay_arr[(long long)row * 32 + hv];
    const float beta = beta_arr[(long long)row * 32 + hv];
    const float vraw = bf2f(mix[(long long)row * 8192 + 4096 + hv * 128 + vrow]);
    const float bv = (vraw - decay * dot) * beta;
    #pragma unroll
    for (int m = 0; m < 16; ++m) s[m] = fmaf(s[m], decay, kv[m] * bv);
    float ov = 0.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) ov = fmaf(s[m], qv[m], ov);
    ov += __shfl_xor(ov, 1, 32);
    ov += __shfl_xor(ov, 2, 32);
    ov += __shfl_xor(ov, 4, 32);
    if (j == 0) o_out[(long long)row * 4096 + hv * 128 + vrow] = f2bf(ov);
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        *reinterpret_cast<float4*>(sp + m * 4) = make_float4(s[4 * m], s[4 * m + 1], s[4 * m + 2], s[4 * m + 3]);
}

__global__ void __launch_bounds__(256)
q35_attn_prep_batch_kernel(const u16* __restrict__ qraw, const u16* __restrict__ kraw,
                           const u16* __restrict__ vraw, const float* __restrict__ q_w,
                           const float* __restrict__ k_w, const float* __restrict__ inv_freq,
                           u16* __restrict__ q_out, u16* __restrict__ gate_out,
                           u16* __restrict__ k_base, u16* __restrict__ v_base,
                           u16* __restrict__ vt_base, long long kv_stride, long long vt_stride,
                           const int* __restrict__ slot_arr, const int* __restrict__ pos_arr,
                           int rows, int max_seq, int ntiles) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ti = blockIdx.x * 8 + warp;
    if (ti >= rows * 20) return;
    const int row = ti / 20;
    const int sub = ti - row * 20;
    const int slot = slot_arr[row];
    const int pos = pos_arr[row];
    u16* k_cache = reinterpret_cast<u16*>(reinterpret_cast<char*>(k_base) + (long long)slot * kv_stride);
    u16* v_cache = reinterpret_cast<u16*>(reinterpret_cast<char*>(v_base) + (long long)slot * kv_stride);
    u16* vT_cache = reinterpret_cast<u16*>(reinterpret_cast<char*>(vt_base) + (long long)slot * vt_stride);
    if (sub < 16) {
        const int h = sub;
        const u16* base = qraw + (long long)row * 8192 + h * 512;
        const float c = cosf((float)pos * inv_freq[lane]);
        const float sn = sinf((float)pos * inv_freq[lane]);
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            xv[m] = bf2f(base[d]);
            sq += xv[m] * xv[m];
            gate_out[(long long)row * 4096 + h * 256 + d] = base[256 + d];
        }
        sq = warp_reduce_sum(sq);
        const float rms = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);
        float yv[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            yv[m] = xv[m] * rms * q_w[d];
        }
        const float a = yv[0], b = yv[1];
        yv[0] = a * c - b * sn;
        yv[1] = b * c + a * sn;
        u16* dst = q_out + (long long)row * 4096 + h * 256;
        #pragma unroll
        for (int m = 0; m < 8; ++m) dst[lane + 32 * m] = f2bf(yv[m]);
    } else if (sub < 18) {
        const int kvh = sub - 16;
        const u16* base = kraw + (long long)row * 512 + kvh * 256;
        const float c = cosf((float)pos * inv_freq[lane]);
        const float sn = sinf((float)pos * inv_freq[lane]);
        float xv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            xv[m] = bf2f(base[d]);
            sq += xv[m] * xv[m];
        }
        sq = warp_reduce_sum(sq);
        const float rms = rsqrtf(sq * (1.0f / 256.0f) + 1e-6f);
        float yv[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            yv[m] = xv[m] * rms * k_w[d];
        }
        const float a = yv[0], b = yv[1];
        yv[0] = a * c - b * sn;
        yv[1] = b * c + a * sn;
        u16* dst = k_cache + ((long long)kvh * max_seq + pos) * 256;
        #pragma unroll
        for (int m = 0; m < 8; ++m) dst[lane + 32 * m] = f2bf(yv[m]);
    } else {
        const int kvh = sub - 18;
        const u16* src = vraw + (long long)row * 512 + kvh * 256;
        u16* dst = v_cache + ((long long)kvh * max_seq + pos) * 256;
        const int tile = pos >> 5, key = pos & 31;
        u16* tdst = vT_cache + ((long long)kvh * ntiles + tile) * 8192 + key;
        for (int c = lane * 8; c < 256; c += 32 * 8) {
            const int2 lo = *reinterpret_cast<const int2*>(src + c);
            const int2 hi = *reinterpret_cast<const int2*>(src + c + 4);
            int2* d2 = reinterpret_cast<int2*>(dst + c);
            d2[0] = lo; d2[1] = hi;
            const unsigned short vv[8] = {
                (unsigned short)(lo.x & 0xffff), (unsigned short)(lo.x >> 16),
                (unsigned short)(lo.y & 0xffff), (unsigned short)(lo.y >> 16),
                (unsigned short)(hi.x & 0xffff), (unsigned short)(hi.x >> 16),
                (unsigned short)(hi.y & 0xffff), (unsigned short)(hi.y >> 16)};
            #pragma unroll
            for (int m = 0; m < 8; ++m) tdst[(c + m) * 32] = vv[m];
        }
    }
}

__global__ void __launch_bounds__(256)
q35_attn_decode_batch_kernel(const u16* __restrict__ q, const u16* __restrict__ k_base,
                             const u16* __restrict__ v_base, long long kv_stride,
                             const int* __restrict__ slot_arr, const int* __restrict__ pos_arr,
                             u16* __restrict__ out, int max_seq) {
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int slot = slot_arr[row];
    const int kv_len = pos_arr[row] + 1;
    const u16* k_cache = reinterpret_cast<const u16*>(reinterpret_cast<const char*>(k_base) + (long long)slot * kv_stride);
    const u16* v_cache = reinterpret_cast<const u16*>(reinterpret_cast<const char*>(v_base) + (long long)slot * kv_stride);
    const int kvh = h >> 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sm[8], sl[8], so[8 * 256];
    const u16* qp = q + (long long)row * 4096 + h * 256;
    float qr[8], o[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        qr[m] = bf2f(qp[lane + 32 * m]);
        o[m] = 0.0f;
    }
    float mr = -1e30f, lr = 0.0f;
    for (int j = warp; j < kv_len; j += 8) {
        const long long off = ((long long)kvh * max_seq + j) * 256;
        float sc = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) sc = fmaf(qr[m], bf2f(k_cache[off + lane + 32 * m]), sc);
        sc = warp_reduce_sum(sc) * 0.0625f;
        const float mn = fmaxf(mr, sc);
        const float alpha = expf(mr - mn);
        const float p = expf(sc - mn);
        lr = lr * alpha + p;
        mr = mn;
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            o[m] = o[m] * alpha + p * bf2f(v_cache[off + lane + 32 * m]);
    }
    if (lane == 0) { sm[warp] = mr; sl[warp] = lr; }
    #pragma unroll
    for (int m = 0; m < 8; ++m) so[warp * 256 + lane + 32 * m] = o[m];
    __syncthreads();
    if (warp == 0) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, sm[w]);
        float gl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gl += sl[w] * expf(sm[w] - gm);
        const float inv = 1.0f / gl;
        u16* op = out + (long long)row * 4096 + h * 256;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = lane + 32 * m;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += so[w * 256 + d] * expf(sm[w] - gm);
            op[d] = f2bf(acc * inv);
        }
    }
}

// ---------------- attention output gate ----------------
__global__ void __launch_bounds__(256)
q35_gate_mul_kernel(const u16* __restrict__ attn, const u16* __restrict__ gate,
                    u16* __restrict__ out, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const u16* a = attn + (long long)t * 4096;
    const u16* g = gate + (long long)t * 4096;
    u16* o = out + (long long)t * 4096;
    for (int c0 = tid * 8; c0 < 4096; c0 += 256 * 8) {
        float av[8], gv[8], ov[8];
        ld8_bf16_a8(a + c0, av);
        ld8_bf16_a8(g + c0, gv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s = 1.0f / (1.0f + expf(-gv[i]));
            ov[i] = av[i] * s;
        }
        st8_bf16(o + c0, ov);
    }
}
// fused gate mul + per-row int8 quant (matches SGLang fused_sigmoid_mul quant=True)
__global__ void __launch_bounds__(256)
q35_gate_mul_quant_kernel(const u16* __restrict__ attn, const u16* __restrict__ gate,
                          signed char* __restrict__ qx, float* __restrict__ xs, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* a = attn + (long long)t * 4096;
    const u16* g = gate + (long long)t * 4096;
    float amax = 0.0f;
    // two 8-wide chunks per thread (K=4096)
    for (int c0 = tid * 8; c0 < 4096; c0 += 256 * 8) {
        float av[8], gv[8];
        ld8_bf16_a8(a + c0, av);
        ld8_bf16_a8(g + c0, gv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(av[i] / (1.0f + expf(-gv[i]))));
    }
    amax = block_reduce_max(amax, sh);
    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 127.0f);
    const float inv = 1.0f / scale;
    if (tid == 0) xs[t] = scale;
    signed char* qr = qx + (long long)t * 4096;
    for (int c0 = tid * 8; c0 < 4096; c0 += 256 * 8) {
        float av[8], gv[8];
        ld8_bf16_a8(a + c0, av);
        ld8_bf16_a8(g + c0, gv);
        signed char q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = av[i] / (1.0f + expf(-gv[i]));
            q[i] = (signed char)fminf(fmaxf(round_away(v * inv), -127.0f), 127.0f);
        }
        *reinterpret_cast<int2*>(qr + c0) = *reinterpret_cast<const int2*>(q);
    }
}
