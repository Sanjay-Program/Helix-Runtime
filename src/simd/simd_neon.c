/*
 * BDNA NEON Kernels - ARM / Apple Silicon
 */
#include "bdna.h"
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>

void bdna_gemv_f32_neon(const float* A, const float* x, float* y, int M, int N) {
    for (int i = 0; i < M; i++) {
        float32x4_t sum = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j <= N - 4; j += 4) {
            sum = vfmaq_f32(sum, vld1q_f32(&A[i*N+j]), vld1q_f32(&x[j]));
        }
        float total = vaddvq_f32(sum);
        for (; j < N; j++) total += A[i*N+j] * x[j];
        y[i] = total;
    }
}

typedef struct {
    const float* A;
    const float* B;
    float* C;
    int M, N, K;
} gemm_neon_ctx_t;

static void gemm_neon_worker(int start, int end, void* arg) {
    gemm_neon_ctx_t* ctx = (gemm_neon_ctx_t*)arg;
    const float* A = ctx->A; const float* B = ctx->B; float* C = ctx->C;
    int M = ctx->M, N = ctx->N, K = ctx->K;
    
    memset(&C[start * N], 0, (end - start) * N * sizeof(float));
    const int BM = 64, BN = 64, BK = 128;
    for (int i0 = start; i0 < end; i0 += BM) {
        int imax = (i0 + BM < end) ? i0 + BM : end;
        for (int j0 = 0; j0 < N; j0 += BN) {
            int jmax = (j0 + BN < N) ? j0 + BN : N;
            for (int k0 = 0; k0 < K; k0 += BK) {
                int kmax = (k0 + BK < K) ? k0 + BK : K;
                for (int i = i0; i < imax; i += 4) {
                    int ii_max = (i + 4 <= imax) ? 4 : (imax - i);
                    for (int j = j0; j < jmax; j += 4) {
                        float32x4_t c[4];
                        for (int ii = 0; ii < ii_max; ii++) c[ii] = vld1q_f32(&C[(i+ii)*N+j]);
                        for (int k = k0; k < kmax; k++) {
                            float32x4_t b = vld1q_f32(&B[k*N+j]);
                            for (int ii = 0; ii < ii_max; ii++) {
                                float32x4_t a = vdupq_n_f32(A[(i+ii)*K+k]);
                                c[ii] = vmlaq_f32(c[ii], a, b);
                            }
                        }
                        for (int ii = 0; ii < ii_max; ii++) vst1q_f32(&C[(i+ii)*N+j], c[ii]);
                    }
                }
            }
        }
    }
}

void bdna_gemm_f32_neon(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_neon_ctx_t ctx = {A, B, C, M, N, K};
    bdna_parallel_for(0, M, gemm_neon_worker, &ctx);
}

void bdna_relu_f32_neon(const float* x, float* out, size_t n) {
    float32x4_t zero = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(&out[i], vmaxq_f32(vld1q_f32(&x[i]), zero));
    }
    for (; i < n; i++) out[i] = x[i] > 0 ? x[i] : 0;
}

void bdna_add_f32_neon(const float* a, const float* b, float* c, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(&c[i], vaddq_f32(vld1q_f32(&a[i]), vld1q_f32(&b[i])));
    }
    for (; i < n; i++) c[i] = a[i] + b[i];
}

void bdna_layernorm_f32_neon(const float* x, const float* gamma, const float* beta, float* out, int n, float eps) {
    float32x4_t vmean = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmean = vaddq_f32(vmean, vld1q_f32(&x[i]));
    float m[4]; vst1q_f32(m, vmean);
    float mean = m[0]+m[1]+m[2]+m[3];
    for (; i < n; i++) mean += x[i];
    mean /= n;

    float32x4_t vvar = vdupq_n_f32(0.0f);
    float32x4_t vm = vdupq_n_f32(mean);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(&x[i]), vm);
        vvar = vaddq_f32(vvar, vmulq_f32(d, d));
    }
    vst1q_f32(m, vvar);
    float var = m[0]+m[1]+m[2]+m[3];
    for (; i < n; i++) { float d = x[i] - mean; var += d * d; }
    var /= n;

    float inv_std = 1.0f / sqrtf(var + eps);
    float32x4_t vinv = vdupq_n_f32(inv_std);

    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vmulq_f32(vsubq_f32(vld1q_f32(&x[i]), vm), vinv);
        float32x4_t g = gamma ? vld1q_f32(&gamma[i]) : vdupq_n_f32(1.0f);
        float32x4_t b = beta ? vld1q_f32(&beta[i]) : vdupq_n_f32(0.0f);
        vst1q_f32(&out[i], vaddq_f32(vmulq_f32(d, g), b));
    }
    for (; i < n; i++) {
        out[i] = (gamma ? gamma[i] : 1.0f) * (x[i] - mean) * inv_std + (beta ? beta[i] : 0.0f);
    }
}

void bdna_rmsnorm_f32_neon(const float* x, const float* weight, float* out, int n, float eps) {
    float32x4_t vss = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(&x[i]);
        vss = vaddq_f32(vss, vmulq_f32(vx, vx));
    }
    float m[4]; vst1q_f32(m, vss);
    float ss = m[0]+m[1]+m[2]+m[3];
    for (; i < n; i++) ss += x[i] * x[i];

    float rms = sqrtf(ss / n + eps);
    float inv_rms = 1.0f / rms;
    float32x4_t vinv = vdupq_n_f32(inv_rms);

    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vmulq_f32(vld1q_f32(&x[i]), vinv);
        float32x4_t w = weight ? vld1q_f32(&weight[i]) : vdupq_n_f32(1.0f);
        vst1q_f32(&out[i], vmulq_f32(d, w));
    }
    for (; i < n; i++) {
        out[i] = (weight ? weight[i] : 1.0f) * x[i] * inv_rms;
    }
}

void bdna_gelu_f32_neon(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_geluf(x[i]);
}

void bdna_silu_f32_neon(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_siluf(x[i]);
}

#endif /* __ARM_NEON */
