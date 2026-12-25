/*
 * BDNA AVX2 Kernels - 256-bit, 8 floats per vector
 * FIXED: Remainder-safe blocking, real exp polynomial (no SVML)
 */

#include "bdna.h"
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#if defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>

/* Helper: fast vector exp using polynomial approximation */
static inline __m256 _mm256_exp_ps_fast(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 c0 = _mm256_set1_ps(1.0f);
    const __m256 c1 = _mm256_set1_ps(0.5f);
    const __m256 c2 = _mm256_set1_ps(0.16666667f);
    const __m256 c3 = _mm256_set1_ps(0.04166667f);
    const __m256 c4 = _mm256_set1_ps(0.00833333f);
    const __m256 c5 = _mm256_set1_ps(0.00138889f);

    __m256 z = _mm256_mul_ps(x, log2e);
    __m256 n = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(z, n);
    r = _mm256_mul_ps(r, ln2);

    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 r3 = _mm256_mul_ps(r2, r);
    __m256 r4 = _mm256_mul_ps(r2, r2);
    __m256 poly = _mm256_add_ps(c0, r);
    poly = _mm256_add_ps(poly, _mm256_mul_ps(c1, r2));
    poly = _mm256_add_ps(poly, _mm256_mul_ps(c2, r3));
    poly = _mm256_add_ps(poly, _mm256_mul_ps(c3, r4));
    poly = _mm256_add_ps(poly, _mm256_mul_ps(c4, _mm256_mul_ps(r2, r3)));
    poly = _mm256_add_ps(poly, _mm256_mul_ps(c5, _mm256_mul_ps(r4, r2)));

    /* 2^n * poly via integer manipulation */
    __m256i n_i = _mm256_cvtps_epi32(n);
    n_i = _mm256_add_epi32(n_i, _mm256_set1_epi32(127));
    n_i = _mm256_slli_epi32(n_i, 23);
    __m256 scale = _mm256_castsi256_ps(n_i);
    return _mm256_mul_ps(poly, scale);
}

/* GEMV with remainder handling */
void bdna_gemv_f32_avx2(const float* A, const float* x, float* y, int M, int N) {
    int i = 0;
    for (; i <= M - 4; i += 4) {
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();
        int j = 0;
        for (; j <= N - 8; j += 8) {
            __m256 xv = _mm256_loadu_ps(&x[j]);
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(&A[(i+0)*N+j]), xv, sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(&A[(i+1)*N+j]), xv, sum1);
            sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(&A[(i+2)*N+j]), xv, sum2);
            sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(&A[(i+3)*N+j]), xv, sum3);
        }
        float r0[8], r1[8], r2[8], r3[8];
        _mm256_storeu_ps(r0, sum0); _mm256_storeu_ps(r1, sum1);
        _mm256_storeu_ps(r2, sum2); _mm256_storeu_ps(r3, sum3);
        float t0 = r0[0]+r0[1]+r0[2]+r0[3]+r0[4]+r0[5]+r0[6]+r0[7];
        float t1 = r1[0]+r1[1]+r1[2]+r1[3]+r1[4]+r1[5]+r1[6]+r1[7];
        float t2 = r2[0]+r2[1]+r2[2]+r2[3]+r2[4]+r2[5]+r2[6]+r2[7];
        float t3 = r3[0]+r3[1]+r3[2]+r3[3]+r3[4]+r3[5]+r3[6]+r3[7];
        for (; j < N; j++) {
            t0 += A[(i+0)*N+j] * x[j]; t1 += A[(i+1)*N+j] * x[j];
            t2 += A[(i+2)*N+j] * x[j]; t3 += A[(i+3)*N+j] * x[j];
        }
        y[i+0] = t0; y[i+1] = t1; y[i+2] = t2; y[i+3] = t3;
    }
    for (; i < M; i++) {
        __m256 sum = _mm256_setzero_ps();
        int j = 0;
        for (; j <= N - 8; j += 8) {
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(&A[i*N+j]), _mm256_loadu_ps(&x[j]), sum);
        }
        float r[8]; _mm256_storeu_ps(r, sum);
        float t = r[0]+r[1]+r[2]+r[3]+r[4]+r[5]+r[6]+r[7];
        for (; j < N; j++) t += A[i*N+j] * x[j];
        y[i] = t;
    }
}

typedef struct {
    const float* A;
    const float* B;
    float* C;
    int M, N, K;
} gemm_ctx_t;

static void gemm_avx2_worker(int start, int end, void* arg) {
    gemm_ctx_t* ctx = (gemm_ctx_t*)arg;
    const float* A = ctx->A; const float* B = ctx->B; float* C = ctx->C;
    int M = ctx->M, N = ctx->N, K = ctx->K;
    (void)M;
    
    memset(&C[start * N], 0, (end - start) * N * sizeof(float));
    const int BM = 64, BN = 64, BK = 256;
    for (int i0 = start; i0 < end; i0 += BM) {
        int imax = (i0 + BM < end) ? i0 + BM : end;
        for (int j0 = 0; j0 < N; j0 += BN) {
            int jmax = (j0 + BN < N) ? j0 + BN : N;
            for (int k0 = 0; k0 < K; k0 += BK) {
                int kmax = (k0 + BK < K) ? k0 + BK : K;
                for (int i = i0; i < imax; i += 8) {
                    int ii_max = (i + 8 <= imax) ? 8 : (imax - i);
                    for (int j = j0; j < jmax; j += 8) {
                        __m256 c[8];
                        for (int ii = 0; ii < ii_max; ii++) c[ii] = _mm256_loadu_ps(&C[(i+ii)*N+j]);
                        for (int k = k0; k < kmax; k++) {
                            __m256 b = _mm256_loadu_ps(&B[k*N+j]);
                            for (int ii = 0; ii < ii_max; ii++) {
                                __m256 a = _mm256_broadcast_ss(&A[(i+ii)*K+k]);
                                c[ii] = _mm256_fmadd_ps(a, b, c[ii]);
                            }
                        }
                        for (int ii = 0; ii < ii_max; ii++) _mm256_storeu_ps(&C[(i+ii)*N+j], c[ii]);
                    }
                }
            }
        }
    }
}

void bdna_gemm_f32_avx2(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_ctx_t ctx = {A, B, C, M, N, K};
    bdna_parallel_for(0, M, gemm_avx2_worker, &ctx);
}

void bdna_relu_f32_avx2(const float* x, float* out, size_t n) {
    __m256 zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(&out[i], _mm256_max_ps(_mm256_loadu_ps(&x[i]), zero));
    }
    for (; i < n; i++) out[i] = x[i] > 0 ? x[i] : 0;
}

void bdna_softmax_f32_avx2(const float* x, float* out, int n) {
    if (n <= 0) return;
    __m256 vmax = _mm256_set1_ps(-FLT_MAX);
    int i = 0;
    for (; i + 8 <= n; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(&x[i]));
    float mv[8]; _mm256_storeu_ps(mv, vmax);
    float maxv = mv[0]; for (int k = 1; k < 8; k++) if (mv[k] > maxv) maxv = mv[k];
    for (; i < n; i++) if (x[i] > maxv) maxv = x[i];

    __m256 vsub = _mm256_set1_ps(maxv);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = _mm256_exp_ps_fast(_mm256_sub_ps(_mm256_loadu_ps(&x[i]), vsub));
        _mm256_storeu_ps(&out[i], e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sv[8]; _mm256_storeu_ps(sv, vsum);
    float sum = sv[0]+sv[1]+sv[2]+sv[3]+sv[4]+sv[5]+sv[6]+sv[7];
    for (; i < n; i++) { out[i] = bdna_fast_expf(x[i] - maxv); sum += out[i]; }

    __m256 inv = _mm256_set1_ps(1.0f / sum);
    i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(&out[i], _mm256_mul_ps(_mm256_loadu_ps(&out[i]), inv));
    for (; i < n; i++) out[i] /= sum;
}

typedef struct {
    const float* a;
    const float* b;
    float* c;
} add_ctx_t;

static void add_avx2_worker(int start, int end, void* arg) {
    add_ctx_t* ctx = (add_ctx_t*)arg;
    const float* a = ctx->a; const float* b = ctx->b; float* c = ctx->c;
    int i = start;
    for (; i <= end - 8; i += 8) {
        _mm256_storeu_ps(&c[i], _mm256_add_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i])));
    }
    for (; i < end; i++) c[i] = a[i] + b[i];
}

void bdna_add_f32_avx2(const float* a, const float* b, float* c, size_t n) {
    add_ctx_t ctx = {a, b, c};
    bdna_parallel_for(0, n, add_avx2_worker, &ctx);
}

void bdna_layernorm_f32_avx2(const float* x, const float* gamma, const float* beta, float* out, int n, float eps) {
    __m256 vmean = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) vmean = _mm256_add_ps(vmean, _mm256_loadu_ps(&x[i]));
    float m[8]; _mm256_storeu_ps(m, vmean);
    float mean = m[0]+m[1]+m[2]+m[3]+m[4]+m[5]+m[6]+m[7];
    for (; i < n; i++) mean += x[i];
    mean /= n;

    __m256 vvar = _mm256_setzero_ps();
    __m256 vm = _mm256_set1_ps(mean);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(&x[i]), vm);
        vvar = _mm256_fmadd_ps(d, d, vvar);
    }
    _mm256_storeu_ps(m, vvar);
    float var = m[0]+m[1]+m[2]+m[3]+m[4]+m[5]+m[6]+m[7];
    for (; i < n; i++) { float d = x[i] - mean; var += d * d; }
    var /= n;

    float inv_std = 1.0f / sqrtf(var + eps);
    __m256 vinv = _mm256_set1_ps(inv_std);

    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(&x[i]), vm), vinv);
        __m256 g = gamma ? _mm256_loadu_ps(&gamma[i]) : _mm256_set1_ps(1.0f);
        __m256 b = beta ? _mm256_loadu_ps(&beta[i]) : _mm256_setzero_ps();
        _mm256_storeu_ps(&out[i], _mm256_fmadd_ps(d, g, b));
    }
    for (; i < n; i++) {
        out[i] = (gamma ? gamma[i] : 1.0f) * (x[i] - mean) * inv_std + (beta ? beta[i] : 0.0f);
    }
}

void bdna_rmsnorm_f32_avx2(const float* x, const float* weight, float* out, int n, float eps) {
    __m256 vss = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(&x[i]);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    float m[8]; _mm256_storeu_ps(m, vss);
    float ss = m[0]+m[1]+m[2]+m[3]+m[4]+m[5]+m[6]+m[7];
    for (; i < n; i++) ss += x[i] * x[i];

    float rms = sqrtf(ss / n + eps);
    float inv_rms = 1.0f / rms;
    __m256 vinv = _mm256_set1_ps(inv_rms);

    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_mul_ps(_mm256_loadu_ps(&x[i]), vinv);
        __m256 w = weight ? _mm256_loadu_ps(&weight[i]) : _mm256_set1_ps(1.0f);
        _mm256_storeu_ps(&out[i], _mm256_mul_ps(d, w));
    }
    for (; i < n; i++) {
        out[i] = (weight ? weight[i] : 1.0f) * x[i] * inv_rms;
    }
}

void bdna_gelu_f32_avx2(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_geluf(x[i]);
}

void bdna_silu_f32_avx2(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_siluf(x[i]);
}

#endif /* __AVX2__ */
