#include "bdna_qwen_quant.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static void fill_x(float* x, size_t n, float phase) {
    for (size_t i = 0; i < n; i++) {
        x[i] = sinf((float)i * 0.173f + phase) * 0.7f + cosf((float)i * 0.041f - phase) * 0.3f;
    }
}

static void check_all_modes(uint32_t type, const void* w, size_t n,
                            const float* xf, const bdna_ggml_q8_k_t* xq,
                            const char* label) {
    float* wf = (float*)malloc(n * sizeof(float));
    CHECK(wf != NULL);
    CHECK(bdna_ggml_dequantize_row(type, w, wf, n) == BDNA_OK);
    float ref_f32 = 0.0f;
    for (size_t i = 0; i < n; i++) ref_f32 += wf[i] * xf[i];
    free(wf);

    float s_f32 = bdna_ggml_vec_dot_f32_scalar(type, w, xf, n);
    CHECK(fabsf(s_f32 - ref_f32) < 1e-3f);

    if (type == BDNA_GGML_TYPE_Q4_K || type == BDNA_GGML_TYPE_Q5_K || type == BDNA_GGML_TYPE_Q6_K) {
        float s_q8k = bdna_ggml_vec_dot_q8k_scalar(type, w, xq, n);
        /* Q8_K quantization introduces tiny rounding vs F32, but must be close. */
        if (fabsf(s_q8k - ref_f32) > 0.05f * (1.0f + fabsf(ref_f32))) {
            fprintf(stderr, "FAIL %s q8k_scalar vs f32: ref=%.6f q8k=%.6f\n", label, ref_f32, s_q8k);
            failures++;
        }
        bdna_qkernel_mode_t modes[] = { BDNA_QKERNEL_AVX2_I8, BDNA_QKERNEL_AVX512_VNNI };
        for (int m = 0; m < 2; m++) {
            bdna_ggml_quant_set_kernel_mode(modes[m]);
            if (bdna_ggml_quant_active_mode() != modes[m]) continue;
            float v = bdna_ggml_vec_dot_q8k(type, w, xq, n);
            float diff = fabsf(v - s_q8k);
            if (diff > 1e-3f * (1.0f + fabsf(s_q8k))) {
                fprintf(stderr, "FAIL %s mode=%s scalar_q8k=%.6f simd=%.6f diff=%.6g\n",
                        label, bdna_ggml_quant_mode_name(modes[m]), s_q8k, v, diff);
                failures++;
            }
        }
        bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);
    }
}

static void check_dot4(uint32_t type, const void* w, size_t n,
                       const bdna_ggml_q8_k_t xq[4][2], const char* label) {
    float ref[4], out[4];
    for (int t = 0; t < 4; t++) ref[t] = bdna_ggml_vec_dot_q8k_scalar(type, w, xq[t], n);

    bdna_qkernel_mode_t modes[] = { BDNA_QKERNEL_AVX2_I8, BDNA_QKERNEL_AVX512_VNNI };
    for (int m = 0; m < 2; m++) {
        bdna_ggml_quant_set_kernel_mode(modes[m]);
        if (bdna_ggml_quant_active_mode() != modes[m]) continue;
        bdna_ggml_matmul_q8k_rows(type, (const uint8_t*)w, &xq[0][0], 4, 2, out, 1, 0, 1, n);
        for (int t = 0; t < 4; t++) {
            float diff = fabsf(out[t] - ref[t]);
            if (diff > 1e-3f * (1.0f + fabsf(ref[t]))) {
                fprintf(stderr, "FAIL %s dot4 mode=%s tok=%d ref=%.6f got=%.6f\n",
                        label, bdna_ggml_quant_mode_name(modes[m]), t, ref[t], out[t]);
                failures++;
            }
        }
    }
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);
}

int main(void) {
    /* 1. FP16 roundtrip & BF16 */
    float vals[] = { 0.0f, -0.0f, 1.0f, -2.0f, 0.125f, 3.5f, 123.0f, -0.0005f };
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
        uint16_t h = bdna_ggml_fp32_to_fp16(vals[i]);
        float r = bdna_ggml_fp16_to_fp32(h);
        CHECK(fabsf(r - vals[i]) <= 1e-2f * (1.0f + fabsf(vals[i])));
    }
    CHECK(fabsf(bdna_ggml_bf16_to_fp32(0x3F80u) - 1.0f) < 1e-6f);

    const size_t N = 512;
    float xf[512];
    fill_x(xf, N, 0.0f);
    bdna_ggml_q8_k_t xq[2];
    CHECK(bdna_ggml_quantize_row_q8_k(xf, xq, N) == BDNA_OK);

#if defined(BDNA_HAVE_AVX2_KERNELS)
    /* Verify AVX2 Q8_K quantizer matches scalar bit-for-bit (including zero & outlier blocks). */
    {
        float xedge[512];
        fill_x(xedge, N, 1.23f);
        memset(xedge + 256, 0, 256 * sizeof(float));
        xedge[7] = -99.5f;
        bdna_ggml_q8_k_t qs[2], qa[2];
        bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
        CHECK(bdna_ggml_quantize_row_q8_k(xedge, qs, N) == BDNA_OK);
        bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AVX2_I8);
        if (bdna_ggml_quant_active_mode() == BDNA_QKERNEL_AVX2_I8) {
            CHECK(bdna_ggml_quantize_row_q8_k(xedge, qa, N) == BDNA_OK);
            for (int b = 0; b < 2; b++) {
                CHECK(fabsf(qa[b].d - qs[b].d) <= 1e-7f * (1.0f + fabsf(qs[b].d)));
                CHECK(memcmp(qa[b].qs, qs[b].qs, 256) == 0);
                CHECK(memcmp(qa[b].bsums, qs[b].bsums, sizeof(qa[b].bsums)) == 0);
            }
        }
        bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);
    }
#endif

    bdna_ggml_q8_k_t xq4[4][2];
    for (int t = 0; t < 4; t++) {
        float xt[512];
        fill_x(xt, N, (float)t * 0.7f);
        CHECK(bdna_ggml_quantize_row_q8_k(xt, xq4[t], N) == BDNA_OK);
    }

    /* 2. Q4_K, Q5_K, Q6_K across scalar, AVX2 INT8, and AVX-512 VNNI */
    bdna_ggml_q4_k_t w_q4k[2];
    bdna_ggml_q5_k_t w_q5k[2];
    bdna_ggml_q6_k_t w_q6k[2];
    for (size_t b = 0; b < 2; b++) {
        w_q4k[b].d = bdna_ggml_fp32_to_fp16(0.02f + 0.01f * (float)b);
        w_q4k[b].dmin = bdna_ggml_fp32_to_fp16(0.015f);
        w_q5k[b].d = bdna_ggml_fp32_to_fp16(0.02f);
        w_q5k[b].dmin = bdna_ggml_fp32_to_fp16(0.01f);
        w_q6k[b].d = bdna_ggml_fp32_to_fp16(0.01f + 0.005f * (float)b);
        for (int j = 0; j < 12; j++) {
            w_q4k[b].scales[j] = (uint8_t)((b * 71 + j * 31 + 17) & 0xFFu);
            w_q5k[b].scales[j] = (uint8_t)((j * 19 + 3 + b * 7) & 0xFFu);
        }
        for (int j = 0; j < 32; j++) w_q5k[b].qh[j] = (uint8_t)((j * 37 + b * 11) & 0xFFu);
        for (int j = 0; j < 128; j++) {
            w_q4k[b].qs[j] = (uint8_t)((b * 97 + j * 43 + 5) & 0xFFu);
            w_q5k[b].qs[j] = (uint8_t)((j * 61 + b * 13) & 0xFFu);
            w_q6k[b].ql[j] = (uint8_t)((j * 41 + b * 23) & 0xFFu);
        }
        for (int j = 0; j < 64; j++) w_q6k[b].qh[j] = (uint8_t)((j * 73 + b * 17) & 0xFFu);
        for (int j = 0; j < 16; j++) w_q6k[b].scales[j] = (int8_t)((int)((j * 19 + b * 7) % 127) - 63);
    }

    check_all_modes(BDNA_GGML_TYPE_Q4_K, w_q4k, N, xf, xq, "Q4_K");
    check_all_modes(BDNA_GGML_TYPE_Q5_K, w_q5k, N, xf, xq, "Q5_K");
    check_all_modes(BDNA_GGML_TYPE_Q6_K, w_q6k, N, xf, xq, "Q6_K");
    check_dot4(BDNA_GGML_TYPE_Q4_K, w_q4k, N, xq4, "Q4_K");
    check_dot4(BDNA_GGML_TYPE_Q6_K, w_q6k, N, xq4, "Q6_K");

    /* 2b. Verify 4-row matvec and 8-token batched matmul parity */
    bdna_ggml_q4_k_t w4_q4k[4 * 2];
    bdna_ggml_q6_k_t w4_q6k[4 * 2];
    for (int r = 0; r < 4; r++) {
        memcpy(&w4_q4k[r * 2], w_q4k, sizeof(w_q4k));
        memcpy(&w4_q6k[r * 2], w_q6k, sizeof(w_q6k));
        w4_q4k[r * 2].scales[0] = (uint8_t)((w4_q4k[r * 2].scales[0] + r * 3) & 0x3F);
        w4_q6k[r * 2].scales[0] = (int8_t)(r * 5 - 7);
    }
    bdna_ggml_q8_k_t xq8[8][2];
    for (int t = 0; t < 8; t++) {
        float xt[512]; fill_x(xt, N, (float)t * 0.45f);
        CHECK(bdna_ggml_quantize_row_q8_k(xt, xq8[t], N) == BDNA_OK);
    }
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_SCALAR);
    float ref4_4[4], ref4_6[4], ref8_4[8], ref8_6[8];
    bdna_ggml_matvec_q8k_rows(BDNA_GGML_TYPE_Q4_K, (const uint8_t*)w4_q4k, xq, ref4_4, 0, 4, N);
    bdna_ggml_matvec_q8k_rows(BDNA_GGML_TYPE_Q6_K, (const uint8_t*)w4_q6k, xq, ref4_6, 0, 4, N);
    bdna_ggml_matmul_q8k_rows(BDNA_GGML_TYPE_Q4_K, (const uint8_t*)w_q4k, &xq8[0][0], 8, 2, ref8_4, 1, 0, 1, N);
    bdna_ggml_matmul_q8k_rows(BDNA_GGML_TYPE_Q6_K, (const uint8_t*)w_q6k, &xq8[0][0], 8, 2, ref8_6, 1, 0, 1, N);
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AVX512_VNNI);
    if (bdna_ggml_quant_active_mode() == BDNA_QKERNEL_AVX512_VNNI) {
        float got4_4[4], got4_6[4], got8_4[8], got8_6[8];
        bdna_ggml_matvec_q8k_rows(BDNA_GGML_TYPE_Q4_K, (const uint8_t*)w4_q4k, xq, got4_4, 0, 4, N);
        bdna_ggml_matvec_q8k_rows(BDNA_GGML_TYPE_Q6_K, (const uint8_t*)w4_q6k, xq, got4_6, 0, 4, N);
        bdna_ggml_matmul_q8k_rows(BDNA_GGML_TYPE_Q4_K, (const uint8_t*)w_q4k, &xq8[0][0], 8, 2, got8_4, 1, 0, 1, N);
        bdna_ggml_matmul_q8k_rows(BDNA_GGML_TYPE_Q6_K, (const uint8_t*)w_q6k, &xq8[0][0], 8, 2, got8_6, 1, 0, 1, N);
        for (int r = 0; r < 4; r++) {
            CHECK(fabsf(got4_4[r] - ref4_4[r]) < 1e-3f * (1.0f + fabsf(ref4_4[r])));
            CHECK(fabsf(got4_6[r] - ref4_6[r]) < 1e-3f * (1.0f + fabsf(ref4_6[r])));
        }
        for (int t = 0; t < 8; t++) {
            CHECK(fabsf(got8_4[t] - ref8_4[t]) < 1e-3f * (1.0f + fabsf(ref8_4[t])));
            CHECK(fabsf(got8_6[t] - ref8_6[t]) < 1e-3f * (1.0f + fabsf(ref8_6[t])));
        }
    }
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);

#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
    /* 2c. Helix 3.0: Verify 16-row repacked broadcast-VPDPBUSD Q4_K & Q6_K parity (T=1,4,8,9). */
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AVX512_VNNI);
    if (bdna_ggml_quant_active_mode() == BDNA_QKERNEL_AVX512_VNNI) {
        bdna_ggml_q4_k_t w16_q4[16 * 2];
        bdna_ggml_q6_k_t w16_q6[16 * 2];
        for (int r = 0; r < 16; r++) {
            for (int b = 0; b < 2; b++) {
                w16_q4[r * 2 + b] = w_q4k[b];
                w16_q6[r * 2 + b] = w_q6k[b];
                w16_q4[r * 2 + b].d = bdna_ggml_fp32_to_fp16(0.01f + 0.002f * (float)r);
                w16_q4[r * 2 + b].scales[0] = (uint8_t)((w_q4k[b].scales[0] + r * 5) & 0xFFu);
                w16_q4[r * 2 + b].scales[4] = (uint8_t)((w_q4k[b].scales[4] + r * 3) & 0xFFu);
                w16_q6[r * 2 + b].d = bdna_ggml_fp32_to_fp16(0.01f + 0.001f * (float)r);
                w16_q6[r * 2 + b].scales[r % 16] = (int8_t)(r * 7 - 50);
            }
        }
        bdna_ggml_q8_k_t xq9[9][2];
        for (int t = 0; t < 9; t++) {
            float xt[512];
            fill_x(xt, N, (float)t * 0.37f);
            if (t == 8) xt[0] = -10.0f; /* force -127/+127 edge */
            CHECK(bdna_ggml_quantize_row_q8_k(xt, xq9[t], N) == BDNA_OK);
        }
        size_t b4 = 0, b6 = 0;
        void* p4 = bdna_ggml_repack_p16(BDNA_GGML_TYPE_Q4_K, w16_q4, 16, N, &b4);
        void* p6 = bdna_ggml_repack_p16(BDNA_GGML_TYPE_Q6_K, w16_q6, 16, N, &b6);
        CHECK(p4 != NULL && b4 == 2 * 2432);
        CHECK(p6 != NULL && b6 == 2 * 3392);
        int ts[] = { 1, 4, 8, 9 };
        for (int ti = 0; ti < 4; ti++) {
            int T = ts[ti];
            float out4[9 * 16], out6[9 * 16];
            CHECK(bdna_ggml_matmul_p16_rows(BDNA_GGML_TYPE_Q4_K, p4, &xq9[0][0], (size_t)T, 2, out4, 16, 0, 16, N) == BDNA_OK);
            CHECK(bdna_ggml_matmul_p16_rows(BDNA_GGML_TYPE_Q6_K, p6, &xq9[0][0], (size_t)T, 2, out6, 16, 0, 16, N) == BDNA_OK);
            for (int t = 0; t < T; t++) {
                for (int r = 0; r < 16; r++) {
                    float r4 = bdna_ggml_vec_dot_q8k_scalar(BDNA_GGML_TYPE_Q4_K, &w16_q4[r * 2], xq9[t], N);
                    float r6 = bdna_ggml_vec_dot_q8k_scalar(BDNA_GGML_TYPE_Q6_K, &w16_q6[r * 2], xq9[t], N);
                    float d4 = fabsf(out4[t * 16 + r] - r4);
                    float d6 = fabsf(out6[t * 16 + r] - r6);
                    if (d4 > 1e-3f * (1.0f + fabsf(r4))) {
                        fprintf(stderr, "FAIL Q4_K p16 T=%d t=%d r=%d ref=%.6f got=%.6f\n", T, t, r, r4, out4[t * 16 + r]);
                        failures++;
                    }
                    if (d6 > 1e-3f * (1.0f + fabsf(r6))) {
                        fprintf(stderr, "FAIL Q6_K p16 T=%d t=%d r=%d ref=%.6f got=%.6f\n", T, t, r, r6, out6[t * 16 + r]);
                        failures++;
                    }
                }
            }
        }
        free(p4); free(p6);
    }
    bdna_ggml_quant_set_kernel_mode(BDNA_QKERNEL_AUTO);
#endif

    /* 3. F32, F16, Q8_0, Q4_0, Q4_1 */
    float w_f32[512]; uint16_t w_f16[512];
    for (size_t i = 0; i < N; i++) { w_f32[i] = cosf((float)i * 0.23f); w_f16[i] = bdna_ggml_fp32_to_fp16(w_f32[i]); }
    check_all_modes(BDNA_GGML_TYPE_F32, w_f32, N, xf, xq, "F32");
    check_all_modes(BDNA_GGML_TYPE_F16, w_f16, N, xf, xq, "F16");

    bdna_ggml_q8_0_t w_q8[16]; bdna_ggml_q4_0_t w_q40[16]; bdna_ggml_q4_1_t w_q41[16];
    for (size_t b = 0; b < 16; b++) {
        w_q8[b].d = bdna_ggml_fp32_to_fp16(0.05f);
        w_q40[b].d = bdna_ggml_fp32_to_fp16(0.125f);
        w_q41[b].d = bdna_ggml_fp32_to_fp16(0.1f);
        w_q41[b].m = bdna_ggml_fp32_to_fp16(-0.5f);
        for (int j = 0; j < 32; j++) w_q8[b].qs[j] = (int8_t)((int)((b * 37 + j * 13) % 251) - 125);
        for (int j = 0; j < 16; j++) {
            w_q40[b].qs[j] = (uint8_t)(((b + j) * 29) & 0xFFu);
            w_q41[b].qs[j] = (uint8_t)(((b + j) * 53) & 0xFFu);
        }
    }
    check_all_modes(BDNA_GGML_TYPE_Q8_0, w_q8, N, xf, xq, "Q8_0");
    check_all_modes(BDNA_GGML_TYPE_Q4_0, w_q40, N, xf, xq, "Q4_0");
    check_all_modes(BDNA_GGML_TYPE_Q4_1, w_q41, N, xf, xq, "Q4_1");

    if (failures > 0) { fprintf(stderr, "test_qwen_quant: %d failures\n", failures); return 1; }
    printf("test_qwen_quant: PASS (active=%s)\n",
           bdna_ggml_quant_mode_name(bdna_ggml_quant_active_mode()));
    return 0;
}
