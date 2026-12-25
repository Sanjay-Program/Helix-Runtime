/*
 * BDNA SIMD Dispatch Table - Runtime selection
 */
#include "bdna.h"
#include <pthread.h>
#include <string.h>

typedef void (*gemv_fn)(const float*, const float*, float*, int, int);
typedef void (*gemm_fn)(const float*, const float*, float*, int, int, int);
typedef void (*relu_fn)(const float*, float*, size_t);
typedef void (*act_fn)(const float*, float*, size_t);
typedef void (*add_fn)(const float*, const float*, float*, size_t);
typedef void (*layernorm_fn)(const float*, const float*, const float*, float*, int, float);
typedef void (*rmsnorm_fn)(const float*, const float*, float*, int, float);

typedef struct {
    gemv_fn gemv;
    gemm_fn gemm;
    relu_fn relu;
    act_fn gelu;
    act_fn silu;
    add_fn add;
    layernorm_fn layernorm;
    rmsnorm_fn rmsnorm;
    const char* name;
} dispatch_t;

static dispatch_t g_dispatch = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, "uninit"};
static pthread_once_t g_dispatch_once = PTHREAD_ONCE_INIT;

/* Prototypes for all kernels */
extern void bdna_gemv_f32_avx2(const float*, const float*, float*, int, int);
extern void bdna_gemm_f32_avx2(const float*, const float*, float*, int, int, int);
extern void bdna_relu_f32_avx2(const float*, float*, size_t);
extern void bdna_gelu_f32_avx2(const float*, float*, size_t);
extern void bdna_silu_f32_avx2(const float*, float*, size_t);
extern void bdna_add_f32_avx2(const float*, const float*, float*, size_t);
extern void bdna_layernorm_f32_avx2(const float*, const float*, const float*, float*, int, float);
extern void bdna_rmsnorm_f32_avx2(const float*, const float*, float*, int, float);

extern void bdna_gemv_f32_neon(const float*, const float*, float*, int, int);
extern void bdna_gemm_f32_neon(const float*, const float*, float*, int, int, int);
extern void bdna_relu_f32_neon(const float*, float*, size_t);
extern void bdna_gelu_f32_neon(const float*, float*, size_t);
extern void bdna_silu_f32_neon(const float*, float*, size_t);
extern void bdna_add_f32_neon(const float*, const float*, float*, size_t);
extern void bdna_layernorm_f32_neon(const float*, const float*, const float*, float*, int, float);
extern void bdna_rmsnorm_f32_neon(const float*, const float*, float*, int, float);

extern void bdna_gemv_f32_scalar(const float*, const float*, float*, int, int);
extern void bdna_gemm_f32_scalar(const float*, const float*, float*, int, int, int);
extern void bdna_relu_f32_scalar(const float*, float*, size_t);
extern void bdna_gelu_f32_scalar(const float*, float*, size_t);
extern void bdna_silu_f32_scalar(const float*, float*, size_t);
extern void bdna_add_f32_scalar(const float*, const float*, float*, size_t);
extern void bdna_layernorm_f32_scalar(const float*, const float*, const float*, float*, int, float);
extern void bdna_rmsnorm_f32_scalar(const float*, const float*, float*, int, float);

static void init_dispatch(void) {
    uint32_t flags = bdna_detect_simd();

    #if defined(BDNA_HAVE_AVX2_KERNELS)
    if ((flags & (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) ==
        (BDNA_SIMD_AVX2 | BDNA_SIMD_FMA)) {
        g_dispatch.gemv = bdna_gemv_f32_avx2;
        g_dispatch.gemm = bdna_gemm_f32_avx2;
        g_dispatch.relu = bdna_relu_f32_avx2;
        g_dispatch.gelu = bdna_gelu_f32_avx2;
        g_dispatch.silu = bdna_silu_f32_avx2;
        g_dispatch.add = bdna_gen_add_f32_avx2; /* Phase 23: Auto-Generated Kernel */
        g_dispatch.layernorm = bdna_layernorm_f32_avx2;
        g_dispatch.rmsnorm = bdna_rmsnorm_f32_avx2;
        g_dispatch.name = "AVX2";
        return;
    }
    #endif
    #if defined(__ARM_NEON)
    if (flags & BDNA_SIMD_NEON) {
        g_dispatch.gemv = bdna_gemv_f32_neon;
        g_dispatch.gemm = bdna_gemm_f32_neon;
        g_dispatch.relu = bdna_relu_f32_neon;
        g_dispatch.gelu = bdna_gelu_f32_neon;
        g_dispatch.silu = bdna_silu_f32_neon;
        g_dispatch.add = bdna_add_f32_neon;
        g_dispatch.layernorm = bdna_layernorm_f32_neon;
        g_dispatch.rmsnorm = bdna_rmsnorm_f32_neon;
        g_dispatch.name = "NEON";
        return;
    }
    #endif
    g_dispatch.gemv = bdna_gemv_f32_scalar;
    g_dispatch.gemm = bdna_gemm_f32_scalar;
    g_dispatch.relu = bdna_relu_f32_scalar;
    g_dispatch.gelu = bdna_gelu_f32_scalar;
    g_dispatch.silu = bdna_silu_f32_scalar;
    g_dispatch.add = bdna_add_f32_scalar;
    g_dispatch.layernorm = bdna_layernorm_f32_scalar;
    g_dispatch.rmsnorm = bdna_rmsnorm_f32_scalar;
    g_dispatch.name = "Scalar";
}

void bdna_gemv_f32(const float* A, const float* x, float* y, int M, int N) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.gemv(A, x, y, M, N);
}
void bdna_gemm_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.gemm(A, B, C, M, N, K);
}
void bdna_relu_f32(const float* x, float* out, size_t n) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.relu(x, out, n);
}
void bdna_gelu_f32(const float* x, float* out, size_t n) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.gelu(x, out, n);
}
void bdna_silu_f32(const float* x, float* out, size_t n) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.silu(x, out, n);
}
void bdna_add_f32(const float* a, const float* b, float* c, size_t n) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.add(a, b, c, n);
}
void bdna_layernorm_f32(const float* x, const float* gamma, const float* beta, float* out, int n, float eps) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.layernorm(x, gamma, beta, out, n, eps);
}
void bdna_rmsnorm_f32(const float* x, const float* weight, float* out, int n, float eps) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    g_dispatch.rmsnorm(x, weight, out, n, eps);
}
const char* bdna_simd_active_name(void) {
    (void)pthread_once(&g_dispatch_once, init_dispatch);
    return g_dispatch.name;
}
