/*
 * BDNA Scalar Fallback Kernels
 */
#include "bdna.h"
#include <string.h>
#include <math.h>

void bdna_gemv_f32_scalar(const float* A, const float* x, float* y, int M, int N) {
    for (int i = 0; i < M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < N; j++) sum += A[i*N+j] * x[j];
        y[i] = sum;
    }
}

void bdna_gemm_f32_scalar(const float* A, const float* B, float* C, int M, int N, int K) {
    memset(C, 0, M * N * sizeof(float));
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a = A[i*K+k];
            for (int j = 0; j < N; j++) C[i*N+j] += a * B[k*N+j];
        }
    }
}

void bdna_relu_f32_scalar(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = x[i] > 0 ? x[i] : 0;
}

void bdna_gelu_f32_scalar(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_geluf(x[i]);
}

void bdna_silu_f32_scalar(const float* x, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = bdna_fast_siluf(x[i]);
}

void bdna_add_f32_scalar(const float* a, const float* b, float* c, size_t n) {
    for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
}

void bdna_layernorm_f32_scalar(const float* x, const float* gamma, const float* beta,
                               float* out, int n, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;

    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    var /= n;

    float inv_std = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; i++) {
        out[i] = (gamma ? gamma[i] : 1.0f) * (x[i] - mean) * inv_std + (beta ? beta[i] : 0.0f);
    }
}

void bdna_rmsnorm_f32_scalar(const float* x, const float* weight, float* out, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float rms = sqrtf(ss / n + eps);
    float inv_rms = 1.0f / rms;
    for (int i = 0; i < n; i++) {
        out[i] = (weight ? weight[i] : 1.0f) * x[i] * inv_rms;
    }
}
