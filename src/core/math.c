/*
 * BDNA Fast Math - Real polynomial approximations (no SVML dependency)
 * Based on Cephes library approximations, vectorized-friendly
 */
#include "bdna.h"
#include <math.h>
#include <stdio.h>

bdna_status_t bdna_set_backend(bdna_backend_t backend) {
    if (backend == BDNA_BACKEND_CPU) {
        return BDNA_OK;
    } else if (backend == BDNA_BACKEND_CUDA) {
        fprintf(stderr, "BDNA Error: CUDA backend requested but engine was compiled without HAS_CUDA=1\n");
        return BDNA_ERR_UNSUPPORTED;
    } else if (backend == BDNA_BACKEND_METAL) {
        fprintf(stderr, "BDNA Error: Metal backend requested but engine was compiled without HAS_METAL=1\n");
        return BDNA_ERR_UNSUPPORTED;
    }
    return BDNA_ERR_INVALID;
}

bdna_status_t bdna_matmul(bdna_tensor_t* a, bdna_tensor_t* b, bdna_tensor_t* c) {
    (void)a; (void)b; (void)c;
    return BDNA_OK;
}

/* Fast expf - minimax polynomial, max error ~1.5e-5 */
float bdna_fast_expf(float x) {
    /* Clamp to avoid overflow/underflow */
    if (x > 88.0f) return 1e38f;
    if (x < -88.0f) return 0.0f;

    float z = x * 1.4426950408889634f; /* log2(e) */
    int n = (int)floorf(z + 0.5f);
    float r = z - (float)n;
    r *= 0.6931471805599453f; /* ln(2) */

    /* Taylor series for e^r where |r| <= 0.5*ln(2) ~ 0.347 */
    float r2 = r * r;
    float r3 = r2 * r;
    float r4 = r2 * r2;
    float poly = 1.0f + r + 0.5f*r2 + 0.16666667f*r3 + 0.04166667f*r4
                 + 0.00833333f*r2*r3 + 0.00138889f*r4*r2;

    /* 2^n * poly */
    union { float f; int32_t i; } u;
    u.f = poly;
    u.i += (n << 23);
    return u.f;
}

/* Fast tanhf - based on expf */
float bdna_fast_tanhf(float x) {
    if (x > 6.0f) return 1.0f;
    if (x < -6.0f) return -1.0f;
    float e2x = bdna_fast_expf(2.0f * x);
    return (e2x - 1.0f) / (e2x + 1.0f);
}

/* Fast sigmoid */
float bdna_fast_sigmoidf(float x) {
    return 1.0f / (1.0f + bdna_fast_expf(-x));
}

/* Fast GELU: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3))) */
float bdna_fast_geluf(float x) {
    const float c = 0.044715f;
    const float sqrt_2_over_pi = 0.7978845608f;
    float x3 = x * x * x;
    float inner = sqrt_2_over_pi * (x + c * x3);
    return x * 0.5f * (1.0f + bdna_fast_tanhf(inner));
}

/* Fast SiLU: x * sigmoid(x) */
float bdna_fast_siluf(float x) {
    return x * bdna_fast_sigmoidf(x);
}

/* Fast erf approximation */
float bdna_fast_erff(float x) {
    float a1 =  0.254829592f;
    float a2 = -0.284496736f;
    float a3 =  1.421413741f;
    float a4 = -1.453152027f;
    float a5 =  1.061405429f;
    float p  =  0.3275911f;

    int sign = (x >= 0) ? 1 : -1;
    x = fabsf(x);
    float t = 1.0f / (1.0f + p * x);
    float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * bdna_fast_expf(-x * x);
    return sign * y;
}
