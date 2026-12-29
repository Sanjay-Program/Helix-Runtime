/*
 * Helix Runtime 5.2 — Native NVIDIA CUDA Compute Kernels
 *
 * NOTE: Compiled ONLY when -DHELIX_ENABLE_CUDA=ON and CUDAToolkit is found.
 * NOT COMPILED OR HARDWARE-TESTED on the Intel UHD GT2 development host.
 *
 * Kernels:
 *   - rmsnorm_f32:    warp-cooperative __shfl_down_sync + rsqrtf
 *   - rope_neox_f32:  in-place NeoX rotary embedding
 *   - silu_mul_f32:   fused SwiGLU activation
 *   - q4k_matvec:     exact GGUF Q4_K (144B/256) warp-cooperative dot product
 *   - q6k_matvec:     exact GGUF Q6_K (210B/256) warp-cooperative dot product
 *   - gqa_attn_f32:   online-softmax causal GQA attention (GPU-resident KV)
 */
#include "cuda_backend.h"

#ifdef HELIX_HAVE_CUDA
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void helix_k_rmsnorm_f32(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ out,
                                    uint32_t cols, float eps) {
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float* xr = x + (size_t)row * cols;
    float* or_ = out + (size_t)row * cols;

    float ss = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        float v = xr[c];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if ((tid & 31u) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) smem[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        or_[c] = xr[c] * inv * w[c];
    }
}

__global__ void helix_k_rope_neox_f32(float* __restrict__ qk,
                                      const float* __restrict__ cos_r,
                                      const float* __restrict__ sin_r,
                                      uint32_t head_dim) {
    uint32_t h = blockIdx.x;
    uint32_t half = head_dim >> 1;
    float* p = qk + (size_t)h * head_dim;
    for (uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = p[i], x1 = p[i + half];
        float c = cos_r[i], s = sin_r[i];
        p[i]        = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
    }
}

__global__ void helix_k_silu_mul_f32(float* __restrict__ gate,
                                     const float* __restrict__ up,
                                     uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

/* Exact GGUF Q4_K (144 bytes / 256 elems): one warp (32 lanes) per output (row, tok). */
__global__ void helix_k_q4k_matvec(const uint8_t* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t rows, uint32_t cols) {
    uint32_t row = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t nb = cols >> 8;
    const uint8_t* rb = w + (size_t)row * nb * 144u;
    const float* xb = x + (size_t)tok * cols;

    uint32_t j = lane >> 3;        /* 0..3 */
    uint32_t l = lane & 7u;        /* 0..7 uint32 word */
    int is0 = (int)(j * 2);
    int is1 = is0 + 1;
    float acc = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t* blk = rb + (size_t)b * 144u;
        __half dh, dmh;
        memcpy(&dh, blk, 2);
        memcpy(&dmh, blk + 2, 2);
        float d = __half2float(dh), dmin = __half2float(dmh);
        const uint8_t* sb = blk + 4;
        uint32_t sc1, m1, sc2, m2;
        if (is0 < 4) { sc1 = sb[is0] & 63u; m1 = sb[is0 + 4] & 63u; }
        else { sc1 = (sb[is0 + 4] & 15u) | ((sb[is0 - 4] >> 6) << 4); m1 = (sb[is0 + 4] >> 4) | ((sb[is0] >> 6) << 4); }
        if (is1 < 4) { sc2 = sb[is1] & 63u; m2 = sb[is1 + 4] & 63u; }
        else { sc2 = (sb[is1 + 4] & 15u) | ((sb[is1 - 4] >> 6) << 4); m2 = (sb[is1 + 4] >> 4) | ((sb[is1] >> 6) << 4); }
        float d1 = d * (float)sc1, mm1 = dmin * (float)m1;
        float d2 = d * (float)sc2, mm2 = dmin * (float)m2;
        uint32_t qw;
        memcpy(&qw, blk + 16 + lane * 4u, 4);
        const float* xp = xb + b * 256u + j * 64u + l * 4u;
        float s1 = 0.0f, sx1 = 0.0f, s2 = 0.0f, sx2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t qb = (qw >> (k * 8)) & 0xFFu;
            float x1 = xp[k], x2 = xp[32 + k];
            s1 += (float)(qb & 15u) * x1; sx1 += x1;
            s2 += (float)(qb >> 4)  * x2; sx2 += x2;
        }
        acc += (d1 * s1 - mm1 * sx1) + (d2 * s2 - mm2 * sx2);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)tok * rows + row] = acc;
}

/* Exact GGUF Q6_K (210 bytes / 256 elems): one warp (32 lanes) per output (row, tok). */
__global__ void helix_k_q6k_matvec(const uint8_t* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t rows, uint32_t cols) {
    uint32_t row = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t nb = cols >> 8;
    const uint8_t* rb = w + (size_t)row * nb * 210u;
    const float* xb = x + (size_t)tok * cols;
    uint32_t is_ = lane >> 4;
    float acc = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t* blk = rb + (size_t)b * 210u;
        __half dh; memcpy(&dh, blk + 208, 2);
        float d = __half2float(dh);
        float bsum = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint8_t* ql = blk + half * 64 + lane;
            const uint8_t* qh = blk + 128 + half * 32 + lane;
            const int8_t* sc = (const int8_t*)(blk + 192 + half * 8) + is_;
            const float* xp = xb + b * 256u + half * 128 + lane;
            uint32_t ql0 = ql[0], ql1 = ql[32], qhb = qh[0];
            float q1 = (float)((ql0 & 15u) | ((qhb & 3u) << 4)) - 32.0f;
            float q2 = (float)((ql1 & 15u) | (((qhb >> 2) & 3u) << 4)) - 32.0f;
            float q3 = (float)((ql0 >> 4)  | (((qhb >> 4) & 3u) << 4)) - 32.0f;
            float q4 = (float)((ql1 >> 4)  | (((qhb >> 6) & 3u) << 4)) - 32.0f;
            bsum += (float)sc[0] * q1 * xp[0]
                  + (float)sc[2] * q2 * xp[32]
                  + (float)sc[4] * q3 * xp[64]
                  + (float)sc[6] * q4 * xp[96];
        }
        acc += d * bsum;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)tok * rows + row] = acc;
}

/* Online-softmax causal GQA attention (GPU-resident KV cache). */
__global__ void helix_k_gqa_attn_f32(const float* __restrict__ q,
                                     const float* __restrict__ kc,
                                     const float* __restrict__ vc,
                                     float* __restrict__ out,
                                     int n_kv_heads, int head_dim, int gqa,
                                     int seq_len, int kv_stride, float scale) {
    int h = blockIdx.x;
    int kvh = h / gqa;
    const float* qh = q + (size_t)h * head_dim;
    float* oh = out + (size_t)h * head_dim;
    int tid = threadIdx.x;

    float mx = -1e30f, ls = 0.0f;
    float oval = 0.0f;
    for (int t = 0; t < seq_len; t++) {
        const float* kh = kc + (size_t)t * kv_stride + (size_t)kvh * head_dim;
        const float* vh = vc + (size_t)t * kv_stride + (size_t)kvh * head_dim;
        float dot = (tid < head_dim) ? (qh[tid] * kh[tid]) : 0.0f;
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffffu, dot, 0) * scale;
        if (sc > mx) {
            float corr = __expf(mx - sc);
            ls *= corr;
            oval *= corr;
            mx = sc;
        }
        float w = __expf(sc - mx);
        ls += w;
        if (tid < head_dim) oval += w * vh[tid];
    }
    if (tid < head_dim) oh[tid] = (ls > 0.0f) ? (oval / ls) : 0.0f;
}

/* Residual add: x[i] += r[i] */
__global__ void helix_k_residual_add_f32(float* __restrict__ x,
                                         const float* __restrict__ r,
                                         uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += r[i];
}

/* GPU-resident FP16 KV cache write */
__global__ void helix_k_kv_store_f16(uint16_t* __restrict__ kc,
                                     uint16_t* __restrict__ vc,
                                     const float* __restrict__ kin,
                                     const float* __restrict__ vin,
                                     uint32_t pos, uint32_t kv_dim) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        __half hk = __float2half_rn(kin[i]);
        __half hv = __float2half_rn(vin[i]);
        size_t off = (size_t)pos * kv_dim + i;
        kc[off] = *reinterpret_cast<const uint16_t*>(&hk);
        vc[off] = *reinterpret_cast<const uint16_t*>(&hv);
    }
}

/* Exact GGUF Q8_0 (34 bytes / 32 elems): 2B f16 scale + 32 x int8. */
__global__ void helix_k_q8_0_matvec(const uint8_t* __restrict__ w,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows, uint32_t cols) {
    uint32_t row = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t lane = threadIdx.x;
    uint32_t nb = cols >> 5;
    const uint8_t* rb = w + (size_t)row * nb * 34u;
    const float* xb = x + (size_t)tok * cols;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t* blk = rb + (size_t)b * 34u;
        __half dh;
        memcpy(&dh, blk, 2);
        float d = __half2float(dh);
        int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
        acc += d * (float)q * xb[b * 32u + lane];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(size_t)tok * rows + row] = acc;
}

/* Online-softmax paged GQA attention over GPU-resident FP16 KV pages. */
__global__ void helix_k_paged_gqa_attn_f16(const float* __restrict__ q,
                                           const uint16_t* const* __restrict__ k_pages,
                                           const uint16_t* const* __restrict__ v_pages,
                                           float* __restrict__ out,
                                           int n_kv_heads, int head_dim, int gqa,
                                           int seq_len, int block_tokens, float scale) {
    int h = blockIdx.x;
    int kvh = h / gqa;
    int kv_stride = n_kv_heads * head_dim;
    const float* qh = q + (size_t)h * head_dim;
    float* oh = out + (size_t)h * head_dim;
    int tid = threadIdx.x;

    float mx = -1e30f, ls = 0.0f, oval = 0.0f;
    for (int t = 0; t < seq_len; t++) {
        int pg = t / block_tokens;
        int off_t = t % block_tokens;
        const uint16_t* kh = k_pages[pg] + (size_t)off_t * kv_stride + (size_t)kvh * head_dim;
        const uint16_t* vh = v_pages[pg] + (size_t)off_t * kv_stride + (size_t)kvh * head_dim;
        float kv = 0.0f, vv = 0.0f;
        if (tid < head_dim) {
            __half hkv, hvv;
            memcpy(&hkv, &kh[tid], 2);
            memcpy(&hvv, &vh[tid], 2);
            kv = __half2float(hkv);
            vv = __half2float(hvv);
        }
        float dot = (tid < head_dim) ? (qh[tid] * kv) : 0.0f;
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffffu, dot, 0) * scale;
        if (sc > mx) {
            float corr = __expf(mx - sc);
            ls *= corr;
            oval *= corr;
            mx = sc;
        }
        float w = __expf(sc - mx);
        ls += w;
        if (tid < head_dim) oval += w * vv;
    }
    if (tid < head_dim) oh[tid] = (ls > 0.0f) ? (oval / ls) : 0.0f;
}

/* Single-token MoE top-k softmax router kernel (up to 64 experts). */
__global__ void helix_k_moe_topk_softmax_f32(const float* __restrict__ logits,
                                             int n_experts, int top_k,
                                             int* __restrict__ out_idx,
                                             float* __restrict__ out_w, int renorm) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float probs[64];
    int used[64];
    int n = n_experts < 64 ? n_experts : 64;
    float mx = -1e30f;
    for (int i = 0; i < n; i++) { used[i] = 0; if (logits[i] > mx) mx = logits[i]; }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { probs[i] = __expf(logits[i] - mx); sum += probs[i]; }
    float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < n; i++) probs[i] *= inv;
    float wsum = 0.0f;
    for (int k = 0; k < top_k && k < n; k++) {
        int best = -1; float bv = -1.0f;
        for (int i = 0; i < n; i++) {
            if (!used[i] && probs[i] > bv) { bv = probs[i]; best = i; }
        }
        used[best] = 1;
        out_idx[k] = best;
        out_w[k] = bv;
        wsum += bv;
    }
    if (renorm && wsum > 0.0f) {
        for (int k = 0; k < top_k && k < n; k++) out_w[k] /= wsum;
    }
}

extern "C" {
int helix_cu_rmsnorm_f32(const float* x, const float* w, float* out,
                         uint32_t rows, uint32_t cols, float eps, void* stream) {
    helix_k_rmsnorm_f32<<<rows, 128, 0, (cudaStream_t)stream>>>(x, w, out, cols, eps);
    return (int)cudaGetLastError();
}
int helix_cu_rope_neox_f32(float* qk, const float* cos_r, const float* sin_r,
                           uint32_t n_heads, uint32_t head_dim, void* stream) {
    helix_k_rope_neox_f32<<<n_heads, 64, 0, (cudaStream_t)stream>>>(qk, cos_r, sin_r, head_dim);
    return (int)cudaGetLastError();
}
int helix_cu_silu_mul_f32(float* gate, const float* up, uint32_t n, void* stream) {
    helix_k_silu_mul_f32<<<(n + 255u) / 256u, 256, 0, (cudaStream_t)stream>>>(gate, up, n);
    return (int)cudaGetLastError();
}
int helix_cu_residual_add_f32(float* x, const float* r, uint32_t n, void* stream) {
    helix_k_residual_add_f32<<<(n + 255u) / 256u, 256, 0, (cudaStream_t)stream>>>(x, r, n);
    return (int)cudaGetLastError();
}
int helix_cu_kv_store_f16(uint16_t* k_cache, uint16_t* v_cache,
                          const float* k_in, const float* v_in,
                          uint32_t pos, uint32_t kv_dim, void* stream) {
    helix_k_kv_store_f16<<<(kv_dim + 255u) / 256u, 256, 0, (cudaStream_t)stream>>>(
        k_cache, v_cache, k_in, v_in, pos, kv_dim);
    return (int)cudaGetLastError();
}
int helix_cu_q4k_matvec(const uint8_t* w, const float* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream) {
    dim3 grid(rows, n_tok, 1);
    helix_k_q4k_matvec<<<grid, 32, 0, (cudaStream_t)stream>>>(w, x, y, rows, cols);
    return (int)cudaGetLastError();
}
int helix_cu_q6k_matvec(const uint8_t* w, const float* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream) {
    dim3 grid(rows, n_tok, 1);
    helix_k_q6k_matvec<<<grid, 32, 0, (cudaStream_t)stream>>>(w, x, y, rows, cols);
    return (int)cudaGetLastError();
}
int helix_cu_q8_0_matvec(const uint8_t* w, const float* x, float* y,
                         uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream) {
    dim3 grid(rows, n_tok, 1);
    helix_k_q8_0_matvec<<<grid, 32, 0, (cudaStream_t)stream>>>(w, x, y, rows, cols);
    return (int)cudaGetLastError();
}
int helix_cu_gqa_attn_f32(const float* q, const float* k_cache, const float* v_cache,
                          float* out, int n_heads, int n_kv_heads, int head_dim,
                          int seq_len, int max_ctx, float scale, void* stream) {
    (void)max_ctx;
    int gqa = n_heads / n_kv_heads;
    int kv_stride = n_kv_heads * head_dim;
    helix_k_gqa_attn_f32<<<n_heads, 32, 0, (cudaStream_t)stream>>>(
        q, k_cache, v_cache, out, n_kv_heads, head_dim, gqa, seq_len, kv_stride, scale);
    return (int)cudaGetLastError();
}
int helix_cu_paged_gqa_attn_f16(const float* q,
                                const uint16_t* const* k_pages,
                                const uint16_t* const* v_pages,
                                float* out, int n_heads, int n_kv_heads, int head_dim,
                                int seq_len, int block_tokens, float scale, void* stream) {
    int gqa = n_heads / n_kv_heads;
    helix_k_paged_gqa_attn_f16<<<n_heads, 32, 0, (cudaStream_t)stream>>>(
        q, k_pages, v_pages, out, n_kv_heads, head_dim, gqa, seq_len, block_tokens, scale);
    return (int)cudaGetLastError();
}
int helix_cu_moe_topk_softmax_f32(const float* logits, int n_experts, int top_k,
                                  int* out_idx, float* out_w, int renorm, void* stream) {
    helix_k_moe_topk_softmax_f32<<<1, 1, 0, (cudaStream_t)stream>>>(
        logits, n_experts, top_k, out_idx, out_w, renorm);
    return (int)cudaGetLastError();
}
}
#endif /* HELIX_HAVE_CUDA */
