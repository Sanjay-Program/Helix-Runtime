#define _POSIX_C_SOURCE 200809L
#include "bdna.h"
#include "bdna_qwen_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static uint16_t f32_to_f16_b(float f) { return bdna_ggml_fp32_to_fp16(f); }

static void bench_one(uint32_t type, const char* name, bdna_qkernel_mode_t mode,
                      const void* w, size_t rows, size_t cols,
                      const float* xf, const bdna_ggml_q8_k_t* xq,
                      const float* ref, int iters) {
    bdna_ggml_quant_set_kernel_mode(mode);
    bdna_qkernel_mode_t active = bdna_ggml_quant_active_mode();
    if (mode != BDNA_QKERNEL_AUTO && active != mode) {
        printf("%-6s %-12s  UNSUPPORTED on this CPU\n", name, bdna_ggml_quant_mode_name(mode));
        return;
    }
    float* out = (float*)malloc(rows * sizeof(float));
    int use_q8k = (mode == BDNA_QKERNEL_AVX2_I8 || mode == BDNA_QKERNEL_AVX512_VNNI);
    if (use_q8k) bdna_ggml_matvec_q8k_rows(type, (const uint8_t*)w, xq, out, 0, rows, cols);
    else         bdna_ggml_matvec_rows(type, (const uint8_t*)w, xf, out, 0, rows, cols);

    double t0 = now_ns();
    for (int it = 0; it < iters; it++) {
        if (use_q8k) bdna_ggml_matvec_q8k_rows(type, (const uint8_t*)w, xq, out, 0, rows, cols);
        else         bdna_ggml_matvec_rows(type, (const uint8_t*)w, xf, out, 0, rows, cols);
    }
    double dt = (now_ns() - t0) / (double)iters;

    size_t n_blocks = (rows * cols) / bdna_ggml_type_block_size(type);
    double bytes = (double)(n_blocks * bdna_ggml_type_block_bytes(type));
    double gbps = bytes / dt; /* bytes/ns = GB/s */
    double ops = 2.0 * (double)rows * (double)cols;
    double gops = ops / dt;

    float max_err = 0.0f;
    for (size_t r = 0; r < rows; r++) {
        float e = fabsf(out[r] - ref[r]);
        if (e > max_err) max_err = e;
    }
    printf("%-6s %-12s  %7.2f ns/blk  %6.2f GB/s  %6.2f GOPS  max_err=%.4e\n",
           name, bdna_ggml_quant_mode_name(mode), dt / (double)n_blocks, gbps, gops, max_err);
    free(out);
}

int main(void) {
    printf("SIMD: %s\n", bdna_simd_name(bdna_detect_simd()));
    const size_t rows = 1024, cols = 1024;
    const size_t nb = (rows * cols) / BDNA_GGML_QK_K;
    const int iters = 200;

    float* xf = (float*)malloc(cols * sizeof(float));
    bdna_ggml_q8_k_t* xq = (bdna_ggml_q8_k_t*)malloc((cols / BDNA_GGML_QK_K) * sizeof(*xq));
    for (size_t i = 0; i < cols; i++) xf[i] = sinf((float)i * 0.13f) * 0.5f;
    bdna_ggml_quantize_row_q8_k(xf, xq, cols);

    bdna_ggml_q4_k_t* q4k = (bdna_ggml_q4_k_t*)malloc(nb * sizeof(*q4k));
    bdna_ggml_q5_k_t* q5k = (bdna_ggml_q5_k_t*)malloc(nb * sizeof(*q5k));
    bdna_ggml_q6_k_t* q6k = (bdna_ggml_q6_k_t*)malloc(nb * sizeof(*q6k));
    for (size_t b = 0; b < nb; b++) {
        q4k[b].d = f32_to_f16_b(0.02f); q4k[b].dmin = f32_to_f16_b(0.01f);
        q5k[b].d = f32_to_f16_b(0.02f); q5k[b].dmin = f32_to_f16_b(0.01f);
        q6k[b].d = f32_to_f16_b(0.01f);
        for (int j = 0; j < 12; j++) { q4k[b].scales[j] = (uint8_t)((b + j * 17) & 255); q5k[b].scales[j] = q4k[b].scales[j]; }
        for (int j = 0; j < 32; j++) q5k[b].qh[j] = (uint8_t)((b + j * 31) & 255);
        for (int j = 0; j < 128; j++) {
            q4k[b].qs[j] = (uint8_t)((b * 3 + j * 29) & 255);
            q5k[b].qs[j] = q4k[b].qs[j];
            q6k[b].ql[j] = q4k[b].qs[j];
        }
        for (int j = 0; j < 64; j++) q6k[b].qh[j] = (uint8_t)((b + j * 43) & 255);
        for (int j = 0; j < 16; j++) q6k[b].scales[j] = (int8_t)((int)((b + j * 13) % 63) - 31);
    }

    float* ref = (float*)malloc(rows * sizeof(float));
    bdna_qkernel_mode_t modes[] = {
        BDNA_QKERNEL_SCALAR, BDNA_QKERNEL_AVX2_F32, BDNA_QKERNEL_AVX2_I8, BDNA_QKERNEL_AVX512_VNNI
    };

    printf("\n=== Matrix 1024x1024 (%d iters, single thread) ===\n", iters);
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
    bdna_ggml_matvec_rows(BDNA_GGML_TYPE_Q4_K, (const uint8_t*)q4k, xf, ref, 0, rows, cols);
    for (int m = 0; m < 4; m++) bench_one(BDNA_GGML_TYPE_Q4_K, "Q4_K", modes[m], q4k, rows, cols, xf, xq, ref, iters);
    printf("\n");
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
    bdna_ggml_matvec_rows(BDNA_GGML_TYPE_Q5_K, (const uint8_t*)q5k, xf, ref, 0, rows, cols);
    for (int m = 0; m < 4; m++) bench_one(BDNA_GGML_TYPE_Q5_K, "Q5_K", modes[m], q5k, rows, cols, xf, xq, ref, iters);
    printf("\n");
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
    bdna_ggml_matvec_rows(BDNA_GGML_TYPE_Q6_K, (const uint8_t*)q6k, xf, ref, 0, rows, cols);
    for (int m = 0; m < 4; m++) bench_one(BDNA_GGML_TYPE_Q6_K, "Q6_K", modes[m], q6k, rows, cols, xf, xq, ref, iters);

    free(ref); free(q6k); free(q5k); free(q4k); free(xq); free(xf);
    return 0;
}
