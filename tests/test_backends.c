#define _POSIX_C_SOURCE 200809L
#include "../src/backend/backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static float max_abs_err(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

int main(void) {
    /* 1. Hardware discovery & auto selection */
    helix_bk_info_t devs[8];
    size_t nd = helix_bk_discover(devs, 8);
    CHECK(nd >= 2);
    CHECK(devs[0].id == HELIX_BK_CPU && devs[0].available == 1);
    char reason[256] = {0};
    helix_bk_id_t sel = helix_bk_select_auto(0, reason, sizeof(reason));
    printf("  auto_select=%s reason=%s\n", helix_bk_name(sel), reason);

    /* 2. Unsupported backend must return clean error (never fake execution) */
    helix_bk_ctx_t* bad = NULL;
    char err[256] = {0};
    CHECK(helix_bk_open(HELIX_BK_CUDA, &bad, err, sizeof(err)) == HELIX_ERR_UNSUPPORTED);
    CHECK(bad == NULL && err[0] != '\0');
    CHECK(helix_bk_open(HELIX_BK_ROCM, &bad, err, sizeof(err)) == HELIX_ERR_UNSUPPORTED);
    CHECK(bad == NULL);

    /* 3. CPU backend buffer + GEMM + SiLU*mul */
    helix_bk_ctx_t* cpu = NULL;
    CHECK(helix_bk_open(HELIX_BK_CPU, &cpu, err, sizeof(err)) == HELIX_OK);
    const uint32_t M = 64, N = 128, K = 128;
    float* A = (float*)malloc((size_t)M * K * sizeof(float));
    float* B = (float*)malloc((size_t)K * N * sizeof(float));
    float* C_cpu = (float*)calloc((size_t)M * N, sizeof(float));
    float* C_vk  = (float*)calloc((size_t)M * N, sizeof(float));
    CHECK(A && B && C_cpu && C_vk);
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = sinf((float)i * 0.013f) * 0.5f;
    for (size_t i = 0; i < (size_t)K * N; i++) B[i] = cosf((float)i * 0.017f) * 0.5f;

    double tc0 = now_ms();
    CHECK(helix_bk_gemm_f32(cpu, A, B, C_cpu, M, N, K) == HELIX_OK);
    double tc_gemm = now_ms() - tc0;

    const uint32_t S = 8192;
    float* g_cpu = (float*)malloc(S * sizeof(float));
    float* g_vk  = (float*)malloc(S * sizeof(float));
    float* up    = (float*)malloc(S * sizeof(float));
    for (uint32_t i = 0; i < S; i++) {
        g_cpu[i] = g_vk[i] = sinf((float)i * 0.01f) * 3.0f;
        up[i] = cosf((float)i * 0.02f);
    }
    double ts0 = now_ms();
    CHECK(helix_bk_silu_mul_f32(cpu, g_cpu, up, S) == HELIX_OK);
    double tc_silu = now_ms() - ts0;

    /* 4. Real Vulkan compute verification on actual GPU if present! */
    helix_bk_info_t vki;
    helix_bk_get_info(HELIX_BK_VULKAN, &vki);
    if (vki.available) {
        helix_bk_ctx_t* vk = NULL;
        CHECK(helix_bk_open(HELIX_BK_VULKAN, &vk, err, sizeof(err)) == HELIX_OK);
        printf("  vulkan_device='%s' api=%s shared=%d heap=%.2f GiB\n",
               helix_bk_ctx_device_name(vk), vki.api_version, vki.mem_is_shared,
               (double)vki.mem_total_bytes / (double)(1ULL << 30));

        /* Buffer round-trip */
        helix_bk_buf_t* buf = NULL;
        CHECK(helix_bk_alloc(vk, 256 * sizeof(float), &buf) == HELIX_OK);
        CHECK(helix_bk_upload(vk, buf, A, 256 * sizeof(float)) == HELIX_OK);
        float rb[256] = {0};
        CHECK(helix_bk_download(vk, buf, rb, 256 * sizeof(float)) == HELIX_OK);
        CHECK(max_abs_err(A, rb, 256) == 0.0f);
        helix_bk_free(vk, buf);

        /* Real GPU SPIR-V GEMM F32 parity */
        double tv0 = now_ms();
        CHECK(helix_bk_gemm_f32(vk, A, B, C_vk, M, N, K) == HELIX_OK);
        double tv_gemm = now_ms() - tv0;
        float gerr = max_abs_err(C_cpu, C_vk, (size_t)M * N);
        double flops = 2.0 * (double)M * (double)N * (double)K;
        printf("  gemm_f32 (%ux%ux%u): max_err=%.2e cpu=%.2fms (%.2f GFLOP/s) vk=%.2fms (%.2f GFLOP/s)\n",
               M, N, K, gerr, tc_gemm, flops / (tc_gemm * 1e6), tv_gemm, flops / (tv_gemm * 1e6));
        CHECK(gerr < 1e-3f);

        /* Real GPU SPIR-V fused SiLU*mul parity */
        double tvs0 = now_ms();
        CHECK(helix_bk_silu_mul_f32(vk, g_vk, up, S) == HELIX_OK);
        double tv_silu = now_ms() - tvs0;
        float serr = max_abs_err(g_cpu, g_vk, S);
        printf("  silu_mul_f32 (N=%u): max_err=%.2e cpu=%.2fms vk=%.2fms\n", S, serr, tc_silu, tv_silu);
        CHECK(serr < 1e-4f);

        /* Larger GPU GEMM 256x256x256 benchmark */
        const uint32_t L = 256;
        float* LA = (float*)malloc((size_t)L * L * sizeof(float));
        float* LB = (float*)malloc((size_t)L * L * sizeof(float));
        float* LC1 = (float*)calloc((size_t)L * L, sizeof(float));
        float* LC2 = (float*)calloc((size_t)L * L, sizeof(float));
        for (size_t i = 0; i < (size_t)L * L; i++) { LA[i] = sinf((float)i * 0.003f); LB[i] = cosf((float)i * 0.005f); }
        double lc0 = now_ms();
        CHECK(helix_bk_gemm_f32(cpu, LA, LB, LC1, L, L, L) == HELIX_OK);
        double lc_ms = now_ms() - lc0;
        double lv0 = now_ms();
        CHECK(helix_bk_gemm_f32(vk, LA, LB, LC2, L, L, L) == HELIX_OK);
        double lv_ms = now_ms() - lv0;
        float lerr = max_abs_err(LC1, LC2, (size_t)L * L);
        double lflops = 2.0 * (double)L * (double)L * (double)L;
        printf("  gemm_f32 (256x256x256): max_err=%.2e cpu=%.2fms (%.2f GFLOP/s) vk=%.2fms (%.2f GFLOP/s) vk_speedup=%.2fx\n",
               lerr, lc_ms, lflops / (lc_ms * 1e6), lv_ms, lflops / (lv_ms * 1e6), lc_ms / lv_ms);
        CHECK(lerr < 1e-3f);
        free(LA); free(LB); free(LC1); free(LC2);

        CHECK(helix_bk_sync(vk) == HELIX_OK);
        helix_bk_close(vk);
    } else {
        printf("  vulkan unavailable on this host; CPU fallback verified\n");
    }

    helix_bk_close(cpu);
    free(A); free(B); free(C_cpu); free(C_vk);
    free(g_cpu); free(g_vk); free(up);
    printf("test_backends PASS\n");
    return 0;
}
