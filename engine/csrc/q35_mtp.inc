// MTP draft-layer kernels for Qwen3.5 (task-local Tandem engine).
#pragma once

// pre_fc_norm_embedding / pre_fc_norm_hidden (GemmaRMSNorm) + channel concat:
//   out[t, 0:2048]  = norm(emb[t]) * w_emb
//   out[t, 2048:4096] = norm(hid[t]) * w_hid
// One block (256 threads) per row; out is bf16 [T, 4096].
__global__ void __launch_bounds__(256)
q35_mtp_prefc_norm_kernel(const u16* __restrict__ emb, const u16* __restrict__ hid,
                          const float* __restrict__ w_emb, const float* __restrict__ w_hid,
                          u16* __restrict__ out, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const u16* e = emb + (long long)t * 2048;
    const u16* h = hid + (long long)t * 2048;
    float ev[8], hv[8];
    float se = 0.0f, shs = 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = tid + 256 * m;
        ev[m] = bf2f(e[d]);
        hv[m] = bf2f(h[d]);
        se += ev[m] * ev[m];
        shs += hv[m] * hv[m];
    }
    const float re = rsqrtf(block_reduce_sum(se, sh) * (1.0f / 2048.0f) + 1e-6f);
    const float rh = rsqrtf(block_reduce_sum(shs, sh) * (1.0f / 2048.0f) + 1e-6f);
    u16* o = out + (long long)t * 4096;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int d = tid + 256 * m;
        o[d] = f2bf(ev[m] * re * w_emb[d]);
        o[2048 + d] = f2bf(hv[m] * rh * w_hid[d]);
    }
}
