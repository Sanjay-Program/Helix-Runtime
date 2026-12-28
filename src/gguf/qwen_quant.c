#include "bdna_qwen_quant.h"
#include "bdna.h"

#include <math.h>
#include <string.h>

_Static_assert(sizeof(bdna_ggml_q4_0_t) == 18, "Q4_0 block must be 18 bytes");
_Static_assert(sizeof(bdna_ggml_q4_1_t) == 20, "Q4_1 block must be 20 bytes");
_Static_assert(sizeof(bdna_ggml_q8_0_t) == 34, "Q8_0 block must be 34 bytes");
_Static_assert(sizeof(bdna_ggml_q4_k_t) == 144, "Q4_K block must be 144 bytes");
_Static_assert(sizeof(bdna_ggml_q5_k_t) == 176, "Q5_K block must be 176 bytes");
_Static_assert(sizeof(bdna_ggml_q6_k_t) == 210, "Q6_K block must be 210 bytes");
_Static_assert(sizeof(bdna_ggml_q8_k_t) == 292, "Q8_K block must be 292 bytes");

static bdna_qkernel_mode_t g_kernel_mode = BDNA_QKERNEL_AUTO;

void bdna_ggml_quant_set_kernel_mode(bdna_qkernel_mode_t mode) {
    g_kernel_mode = mode;
}

void bdna_ggml_quant_set_force_scalar(int force_scalar) {
    g_kernel_mode = force_scalar ? BDNA_QKERNEL_SCALAR : BDNA_QKERNEL_AUTO;
}

int bdna_ggml_quant_avx2_enabled(void) {
#if defined(BDNA_HAVE_AVX2_KERNELS)
    if (g_kernel_mode == BDNA_QKERNEL_SCALAR) return 0;
    uint32_t f = bdna_detect_simd();
    return (f & BDNA_SIMD_AVX2) && (f & BDNA_SIMD_FMA);
#else
    return 0;
#endif
}

int bdna_ggml_quant_vnni_enabled(void) {
#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
    if (g_kernel_mode == BDNA_QKERNEL_SCALAR ||
        g_kernel_mode == BDNA_QKERNEL_AVX2_F32 ||
        g_kernel_mode == BDNA_QKERNEL_AVX2_I8) {
        return 0;
    }
    uint32_t f = bdna_detect_simd();
    return (f & BDNA_SIMD_AVX512F) && (f & BDNA_SIMD_AVX512BW) &&
           (f & BDNA_SIMD_AVX512VL) && (f & BDNA_SIMD_AVX512_VNNI);
#else
    return 0;
#endif
}

bdna_qkernel_mode_t bdna_ggml_quant_active_mode(void) {
    if (g_kernel_mode == BDNA_QKERNEL_SCALAR) return BDNA_QKERNEL_SCALAR;
    if (g_kernel_mode == BDNA_QKERNEL_AVX2_F32) {
        return bdna_ggml_quant_avx2_enabled() ? BDNA_QKERNEL_AVX2_F32 : BDNA_QKERNEL_SCALAR;
    }
    if (g_kernel_mode == BDNA_QKERNEL_AVX2_I8) {
        return bdna_ggml_quant_avx2_enabled() ? BDNA_QKERNEL_AVX2_I8 : BDNA_QKERNEL_SCALAR;
    }
    if (g_kernel_mode == BDNA_QKERNEL_AVX512_VNNI) {
        return bdna_ggml_quant_vnni_enabled() ? BDNA_QKERNEL_AVX512_VNNI : BDNA_QKERNEL_SCALAR;
    }
    if (bdna_ggml_quant_vnni_enabled()) return BDNA_QKERNEL_AVX512_VNNI;
    if (bdna_ggml_quant_avx2_enabled()) return BDNA_QKERNEL_AVX2_I8;
    return BDNA_QKERNEL_SCALAR;
}

const char* bdna_ggml_quant_mode_name(bdna_qkernel_mode_t mode) {
    switch (mode) {
        case BDNA_QKERNEL_AUTO:        return "auto";
        case BDNA_QKERNEL_SCALAR:      return "scalar";
        case BDNA_QKERNEL_AVX2_F32:    return "avx2-f32";
        case BDNA_QKERNEL_AVX2_I8:     return "avx2-i8";
        case BDNA_QKERNEL_AVX512_VNNI: return "avx512-vnni";
        default:                       return "unknown";
    }
}

float bdna_ggml_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t bdna_ggml_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half_mant++;
        return (uint16_t)(sign | half_mant);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t hm = (mant >> 13) + round_bit;
    if (hm >= 0x0400u) {
        hm = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | hm);
}

float bdna_ggml_bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

bdna_status_t bdna_ggml_quantize_row_q8_k(const float* src,
                                          bdna_ggml_q8_k_t* dst, size_t n) {
    if (!src || !dst || (n % BDNA_GGML_QK_K) != 0) return BDNA_ERR_INVALID;
#if defined(BDNA_HAVE_AVX2_KERNELS)
    if (bdna_ggml_quant_avx2_enabled()) {
        bdna_ggml_quantize_row_q8_k_avx2(src, dst, n);
        return BDNA_OK;
    }
#endif
    size_t nb = n / BDNA_GGML_QK_K;
    for (size_t i = 0; i < nb; i++) {
        const float* x = src + i * BDNA_GGML_QK_K;
        float max_val = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < BDNA_GGML_QK_K; j++) {
            float ax = fabsf(x[j]);
            if (ax > amax) { amax = ax; max_val = x[j]; }
        }
        if (amax == 0.0f) {
            dst[i].d = 0.0f;
            memset(dst[i].qs, 0, BDNA_GGML_QK_K);
            memset(dst[i].bsums, 0, sizeof(dst[i].bsums));
            continue;
        }
        float iscale = -127.0f / max_val;
        dst[i].d = 1.0f / iscale;
        for (int j = 0; j < BDNA_GGML_QK_K; j++) {
            int v = (int)lrintf(iscale * x[j]);
            if (v > 127) v = 127;
            else if (v < -128) v = -128;
            dst[i].qs[j] = (int8_t)v;
        }
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            const int8_t* qp = dst[i].qs + j * 16;
            for (int l = 0; l < 16; l++) sum += qp[l];
            dst[i].bsums[j] = (int16_t)sum;
        }
    }
    return BDNA_OK;
}

bdna_status_t bdna_ggml_dequantize_row(uint32_t type, const void* src,
                                       float* dst, size_t n) {
    if (!src || !dst) return BDNA_ERR_INVALID;
    uint64_t blck = bdna_ggml_type_block_size(type);
    if (blck == 0 || (n % blck) != 0) return BDNA_ERR_INVALID;

    switch (type) {
        case BDNA_GGML_TYPE_F32:
            memcpy(dst, src, n * sizeof(float));
            return BDNA_OK;
        case BDNA_GGML_TYPE_F16: {
            const uint16_t* s = (const uint16_t*)src;
            for (size_t i = 0; i < n; i++) dst[i] = bdna_ggml_fp16_to_fp32(s[i]);
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_BF16: {
            const uint16_t* s = (const uint16_t*)src;
            for (size_t i = 0; i < n; i++) dst[i] = bdna_ggml_bf16_to_fp32(s[i]);
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_Q4_0: {
            const bdna_ggml_q4_0_t* x = (const bdna_ggml_q4_0_t*)src;
            size_t nb = n / 32;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(x[i].d);
                float* y = dst + i * 32;
                for (int j = 0; j < 16; j++) {
                    y[j]      = (float)((int)(x[i].qs[j] & 0x0Fu) - 8) * d;
                    y[j + 16] = (float)((int)(x[i].qs[j] >> 4) - 8) * d;
                }
            }
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_Q4_1: {
            const bdna_ggml_q4_1_t* x = (const bdna_ggml_q4_1_t*)src;
            size_t nb = n / 32;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(x[i].d);
                float m = bdna_ggml_fp16_to_fp32(x[i].m);
                float* y = dst + i * 32;
                for (int j = 0; j < 16; j++) {
                    y[j]      = (float)(x[i].qs[j] & 0x0Fu) * d + m;
                    y[j + 16] = (float)(x[i].qs[j] >> 4)    * d + m;
                }
            }
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_Q8_0: {
            const bdna_ggml_q8_0_t* x = (const bdna_ggml_q8_0_t*)src;
            size_t nb = n / 32;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(x[i].d);
                float* y = dst + i * 32;
                for (int j = 0; j < 32; j++) y[j] = (float)x[i].qs[j] * d;
            }
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_Q4_K: {
            const bdna_ggml_q4_k_t* x = (const bdna_ggml_q4_k_t*)src;
            size_t nb = n / BDNA_GGML_QK_K;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* q = x[i].qs;
                float d = bdna_ggml_fp16_to_fp32(x[i].d);
                float dmin = bdna_ggml_fp16_to_fp32(x[i].dmin);
                float* y = dst + i * BDNA_GGML_QK_K;
                int is = 0;
                for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    float d1 = d * (float)sc, m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    float d2 = d * (float)sc, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; l++) y[l]      = d1 * (float)(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; l++) y[l + 32] = d2 * (float)(q[l] >> 4)    - m2;
                    q += 32; y += 64; is += 2;
                }
            }
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_Q5_K: {
            const bdna_ggml_q5_k_t* x = (const bdna_ggml_q5_k_t*)src;
            size_t nb = n / BDNA_GGML_QK_K;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* ql = x[i].qs;
                const uint8_t* qh = x[i].qh;
                float d = bdna_ggml_fp16_to_fp32(x[i].d);
                float dmin = bdna_ggml_fp16_to_fp32(x[i].dmin);
                float* y = dst + i * BDNA_GGML_QK_K;
                int is = 0; uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                    float d1 = d * (float)sc, m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                    float d2 = d * (float)sc, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; l++)
                        y[l]      = d1 * (float)((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; l++)
                        y[l + 32] = d2 * (float)((ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32; y += 64; is += 2;
                    u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
                }
            }
            return BDNA_OK;
        }
        case BDNA_GGML_TYPE_Q6_K: {
            const bdna_ggml_q6_k_t* x = (const bdna_ggml_q6_k_t*)src;
            size_t nb = n / BDNA_GGML_QK_K;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(x[i].d);
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                const int8_t* sc = x[i].scales;
                float* y = dst + i * BDNA_GGML_QK_K;
                for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return BDNA_OK;
        }
        default:
            return BDNA_ERR_UNSUPPORTED;
    }
}

float bdna_ggml_vec_dot_q8k_scalar(uint32_t type, const void* w_row,
                                   const bdna_ggml_q8_k_t* x, size_t n) {
    size_t nb = n / BDNA_GGML_QK_K;
    switch (type) {
        case BDNA_GGML_TYPE_Q4_K: {
            const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
            float sumf = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* q = w[i].qs;
                const int8_t* q8 = x[i].qs;
                int32_t sumi = 0;
                int32_t sumi_min = 0;
                int is = 0;
                for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, w[i].scales, &sc1, &m1);
                    get_scale_min_k4(is + 1, w[i].scales, &sc2, &m2);
                    int32_t d1 = 0, d2 = 0;
                    for (int l = 0; l < 32; l++) d1 += (int32_t)(q[l] & 0x0Fu) * (int32_t)q8[l];
                    for (int l = 0; l < 32; l++) d2 += (int32_t)(q[l] >> 4)    * (int32_t)q8[l + 32];
                    sumi += (int32_t)sc1 * d1 + (int32_t)sc2 * d2;
                    sumi_min += (int32_t)m1 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1])
                              + (int32_t)m2 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
                    q += 32; q8 += 64; is += 2;
                }
                sumf += x[i].d * (bdna_ggml_fp16_to_fp32(w[i].d) * (float)sumi
                                - bdna_ggml_fp16_to_fp32(w[i].dmin) * (float)sumi_min);
            }
            return sumf;
        }
        case BDNA_GGML_TYPE_Q5_K: {
            const bdna_ggml_q5_k_t* w = (const bdna_ggml_q5_k_t*)w_row;
            float sumf = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* ql = w[i].qs;
                const uint8_t* qh = w[i].qh;
                const int8_t* q8 = x[i].qs;
                int32_t sumi = 0, sumi_min = 0;
                int is = 0; uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, w[i].scales, &sc1, &m1);
                    get_scale_min_k4(is + 1, w[i].scales, &sc2, &m2);
                    int32_t d1 = 0, d2 = 0;
                    for (int l = 0; l < 32; l++)
                        d1 += (int32_t)((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) * (int32_t)q8[l];
                    for (int l = 0; l < 32; l++)
                        d2 += (int32_t)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * (int32_t)q8[l + 32];
                    sumi += (int32_t)sc1 * d1 + (int32_t)sc2 * d2;
                    sumi_min += (int32_t)m1 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1])
                              + (int32_t)m2 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
                    ql += 32; q8 += 64; is += 2;
                    u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
                }
                sumf += x[i].d * (bdna_ggml_fp16_to_fp32(w[i].d) * (float)sumi
                                - bdna_ggml_fp16_to_fp32(w[i].dmin) * (float)sumi_min);
            }
            return sumf;
        }
        case BDNA_GGML_TYPE_Q6_K: {
            const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
            float sumf = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* ql = w[i].ql;
                const uint8_t* qh = w[i].qh;
                const int8_t* sc = w[i].scales;
                const int8_t* q8 = x[i].qs;
                const int16_t* bs = x[i].bsums;
                int32_t sumi = 0, sum_b = 0;
                for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
                    int32_t isum = 0;
                    for (int g = 0; g < 2; g++) {
                        int32_t d1 = 0, d2 = 0, d3 = 0, d4 = 0;
                        int base = g * 16;
                        for (int l = base; l < base + 16; l++) {
                            int q1 = (int)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4));
                            int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4));
                            int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4));
                            int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4));
                            d1 += q1 * (int)q8[l +  0];
                            d2 += q2 * (int)q8[l + 32];
                            d3 += q3 * (int)q8[l + 64];
                            d4 += q4 * (int)q8[l + 96];
                        }
                        isum += (int32_t)sc[g + 0] * d1 + (int32_t)sc[g + 2] * d2
                              + (int32_t)sc[g + 4] * d3 + (int32_t)sc[g + 6] * d4;
                        sum_b += (int32_t)sc[g + 0] * bs[g + 0] + (int32_t)sc[g + 2] * bs[g + 2]
                               + (int32_t)sc[g + 4] * bs[g + 4] + (int32_t)sc[g + 6] * bs[g + 6];
                    }
                    sumi += isum;
                    q8 += 128; ql += 64; qh += 32; sc += 8; bs += 8;
                }
                sumf += x[i].d * bdna_ggml_fp16_to_fp32(w[i].d) * (float)(sumi - 32 * sum_b);
            }
            return sumf;
        }
        default:
            return 0.0f;
    }
}

float bdna_ggml_vec_dot_q8k(uint32_t type, const void* w_row,
                            const bdna_ggml_q8_k_t* x, size_t n) {
    bdna_qkernel_mode_t m = bdna_ggml_quant_active_mode();
#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
    if (m == BDNA_QKERNEL_AVX512_VNNI) {
        switch (type) {
            case BDNA_GGML_TYPE_Q4_K: return bdna_ggml_vec_dot_q4_k_q8_k_vnni(w_row, x, n);
            case BDNA_GGML_TYPE_Q5_K: return bdna_ggml_vec_dot_q5_k_q8_k_vnni(w_row, x, n);
            case BDNA_GGML_TYPE_Q6_K: return bdna_ggml_vec_dot_q6_k_q8_k_vnni(w_row, x, n);
            default: break;
        }
    }
#endif
#if defined(BDNA_HAVE_AVX2_KERNELS)
    if (m == BDNA_QKERNEL_AVX2_I8 || m == BDNA_QKERNEL_AVX512_VNNI) {
        switch (type) {
            case BDNA_GGML_TYPE_Q4_K: return bdna_ggml_vec_dot_q4_k_q8_k_avx2(w_row, x, n);
            case BDNA_GGML_TYPE_Q5_K: return bdna_ggml_vec_dot_q5_k_q8_k_avx2(w_row, x, n);
            case BDNA_GGML_TYPE_Q6_K: return bdna_ggml_vec_dot_q6_k_q8_k_avx2(w_row, x, n);
            default: break;
        }
    }
#endif
    (void)m;
    return bdna_ggml_vec_dot_q8k_scalar(type, w_row, x, n);
}

float bdna_ggml_vec_dot_f32_scalar(uint32_t type, const void* w_row,
                                   const float* x, size_t n) {
    switch (type) {
        case BDNA_GGML_TYPE_F32: {
            const float* w = (const float*)w_row;
            float sum = 0.0f;
            for (size_t i = 0; i < n; i++) sum += w[i] * x[i];
            return sum;
        }
        case BDNA_GGML_TYPE_F16: {
            const uint16_t* w = (const uint16_t*)w_row;
            float sum = 0.0f;
            for (size_t i = 0; i < n; i++) sum += bdna_ggml_fp16_to_fp32(w[i]) * x[i];
            return sum;
        }
        case BDNA_GGML_TYPE_BF16: {
            const uint16_t* w = (const uint16_t*)w_row;
            float sum = 0.0f;
            for (size_t i = 0; i < n; i++) sum += bdna_ggml_bf16_to_fp32(w[i]) * x[i];
            return sum;
        }
        case BDNA_GGML_TYPE_Q4_0: {
            const bdna_ggml_q4_0_t* w = (const bdna_ggml_q4_0_t*)w_row;
            size_t nb = n / 32; float sum = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(w[i].d);
                const float* xp = x + i * 32; float bsum = 0.0f;
                for (int j = 0; j < 16; j++)
                    bsum += (float)((int)(w[i].qs[j] & 0x0Fu) - 8) * xp[j]
                          + (float)((int)(w[i].qs[j] >> 4) - 8) * xp[j + 16];
                sum += bsum * d;
            }
            return sum;
        }
        case BDNA_GGML_TYPE_Q4_1: {
            const bdna_ggml_q4_1_t* w = (const bdna_ggml_q4_1_t*)w_row;
            size_t nb = n / 32; float sum = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(w[i].d);
                float m = bdna_ggml_fp16_to_fp32(w[i].m);
                const float* xp = x + i * 32; float qsum = 0.0f, xsum = 0.0f;
                for (int j = 0; j < 16; j++) {
                    qsum += (float)(w[i].qs[j] & 0x0Fu) * xp[j] + (float)(w[i].qs[j] >> 4) * xp[j + 16];
                    xsum += xp[j] + xp[j + 16];
                }
                sum += d * qsum + m * xsum;
            }
            return sum;
        }
        case BDNA_GGML_TYPE_Q8_0: {
            const bdna_ggml_q8_0_t* w = (const bdna_ggml_q8_0_t*)w_row;
            size_t nb = n / 32; float sum = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(w[i].d);
                const float* xp = x + i * 32; float bsum = 0.0f;
                for (int j = 0; j < 32; j++) bsum += (float)w[i].qs[j] * xp[j];
                sum += bsum * d;
            }
            return sum;
        }
        case BDNA_GGML_TYPE_Q4_K: {
            const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
            size_t nb = n / BDNA_GGML_QK_K; float total = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* q = w[i].qs; const float* xp = x + i * BDNA_GGML_QK_K;
                float d = bdna_ggml_fp16_to_fp32(w[i].d), dmin = bdna_ggml_fp16_to_fp32(w[i].dmin);
                float bsum = 0.0f; int is = 0;
                for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, w[i].scales, &sc1, &m1);
                    get_scale_min_k4(is + 1, w[i].scales, &sc2, &m2);
                    float s1 = 0, sx1 = 0, s2 = 0, sx2 = 0;
                    for (int l = 0; l < 32; l++) { s1 += (float)(q[l] & 0x0Fu) * xp[l]; sx1 += xp[l]; }
                    for (int l = 0; l < 32; l++) { s2 += (float)(q[l] >> 4) * xp[l + 32]; sx2 += xp[l + 32]; }
                    bsum += d * ((float)sc1 * s1 + (float)sc2 * s2) - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
                    q += 32; xp += 64; is += 2;
                }
                total += bsum;
            }
            return total;
        }
        case BDNA_GGML_TYPE_Q5_K: {
            const bdna_ggml_q5_k_t* w = (const bdna_ggml_q5_k_t*)w_row;
            size_t nb = n / BDNA_GGML_QK_K; float total = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* ql = w[i].qs; const uint8_t* qh = w[i].qh;
                const float* xp = x + i * BDNA_GGML_QK_K;
                float d = bdna_ggml_fp16_to_fp32(w[i].d), dmin = bdna_ggml_fp16_to_fp32(w[i].dmin);
                float bsum = 0.0f; int is = 0; uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, w[i].scales, &sc1, &m1);
                    get_scale_min_k4(is + 1, w[i].scales, &sc2, &m2);
                    float s1 = 0, sx1 = 0, s2 = 0, sx2 = 0;
                    for (int l = 0; l < 32; l++) {
                        s1 += (float)((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) * xp[l]; sx1 += xp[l];
                    }
                    for (int l = 0; l < 32; l++) {
                        s2 += (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * xp[l + 32]; sx2 += xp[l + 32];
                    }
                    bsum += d * ((float)sc1 * s1 + (float)sc2 * s2) - dmin * ((float)m1 * sx1 + (float)m2 * sx2);
                    ql += 32; xp += 64; is += 2; u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
                }
                total += bsum;
            }
            return total;
        }
        case BDNA_GGML_TYPE_Q6_K: {
            const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
            size_t nb = n / BDNA_GGML_QK_K; float total = 0.0f;
            for (size_t i = 0; i < nb; i++) {
                float d = bdna_ggml_fp16_to_fp32(w[i].d);
                const uint8_t* ql = w[i].ql; const uint8_t* qh = w[i].qh;
                const int8_t* sc = w[i].scales; const float* xp = x + i * BDNA_GGML_QK_K;
                float bsum = 0.0f;
                for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        bsum += (float)sc[is + 0] * (float)q1 * xp[l +  0]
                              + (float)sc[is + 2] * (float)q2 * xp[l + 32]
                              + (float)sc[is + 4] * (float)q3 * xp[l + 64]
                              + (float)sc[is + 6] * (float)q4 * xp[l + 96];
                    }
                    xp += 128; ql += 64; qh += 32; sc += 8;
                }
                total += d * bsum;
            }
            return total;
        }
        default: return 0.0f;
    }
}

float bdna_ggml_vec_dot_f32(uint32_t type, const void* w_row,
                            const float* x, size_t n) {
#if defined(BDNA_HAVE_AVX2_KERNELS)
    if (bdna_ggml_quant_avx2_enabled()) {
        switch (type) {
            case BDNA_GGML_TYPE_Q4_K: return bdna_ggml_vec_dot_q4_k_f32_avx2(w_row, x, n);
            case BDNA_GGML_TYPE_Q6_K: return bdna_ggml_vec_dot_q6_k_f32_avx2(w_row, x, n);
            case BDNA_GGML_TYPE_Q8_0: return bdna_ggml_vec_dot_q8_0_f32_avx2(w_row, x, n);
            case BDNA_GGML_TYPE_F16:  return bdna_ggml_vec_dot_f16_f32_avx2(w_row, x, n);
            case BDNA_GGML_TYPE_F32:  return bdna_ggml_vec_dot_f32_f32_avx2(w_row, x, n);
            default: break;
        }
    }
#endif
    return bdna_ggml_vec_dot_f32_scalar(type, w_row, x, n);
}

bdna_status_t bdna_ggml_matvec_rows(uint32_t type, const uint8_t* w,
                                    const float* x, float* out,
                                    size_t row_start, size_t row_end,
                                    size_t cols) {
    uint64_t blck = bdna_ggml_type_block_size(type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(type);
    if (!w || !x || !out || blck == 0 || bsz == 0 || (cols % blck) != 0)
        return BDNA_ERR_INVALID;
    if (!bdna_ggml_type_supported_qwen3(type)) return BDNA_ERR_UNSUPPORTED;
    size_t row_bytes = (size_t)((cols / blck) * bsz);
#if defined(BDNA_HAVE_AVX2_KERNELS)
    if (bdna_ggml_quant_avx2_enabled()) {
        switch (type) {
            case BDNA_GGML_TYPE_Q4_K:
                for (size_t r = row_start; r < row_end; r++)
                    out[r] = bdna_ggml_vec_dot_q4_k_f32_avx2(w + r * row_bytes, x, cols);
                return BDNA_OK;
            case BDNA_GGML_TYPE_Q6_K:
                for (size_t r = row_start; r < row_end; r++)
                    out[r] = bdna_ggml_vec_dot_q6_k_f32_avx2(w + r * row_bytes, x, cols);
                return BDNA_OK;
            case BDNA_GGML_TYPE_Q8_0:
                for (size_t r = row_start; r < row_end; r++)
                    out[r] = bdna_ggml_vec_dot_q8_0_f32_avx2(w + r * row_bytes, x, cols);
                return BDNA_OK;
            case BDNA_GGML_TYPE_F16:
                for (size_t r = row_start; r < row_end; r++)
                    out[r] = bdna_ggml_vec_dot_f16_f32_avx2(w + r * row_bytes, x, cols);
                return BDNA_OK;
            case BDNA_GGML_TYPE_F32:
                for (size_t r = row_start; r < row_end; r++)
                    out[r] = bdna_ggml_vec_dot_f32_f32_avx2(w + r * row_bytes, x, cols);
                return BDNA_OK;
            default: break;
        }
    }
#endif
    for (size_t r = row_start; r < row_end; r++)
        out[r] = bdna_ggml_vec_dot_f32_scalar(type, w + r * row_bytes, x, cols);
    return BDNA_OK;
}

bdna_status_t bdna_ggml_matvec_q8k_rows(uint32_t type, const uint8_t* w,
                                        const bdna_ggml_q8_k_t* x, float* out,
                                        size_t row_start, size_t row_end,
                                        size_t cols) {
    uint64_t blck = bdna_ggml_type_block_size(type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(type);
    if (!w || !x || !out || blck == 0 || bsz == 0 || (cols % blck) != 0)
        return BDNA_ERR_INVALID;
    size_t row_bytes = (size_t)((cols / blck) * bsz);
    bdna_qkernel_mode_t m = bdna_ggml_quant_active_mode();
#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
    if (m == BDNA_QKERNEL_AVX512_VNNI) {
        if (type == BDNA_GGML_TYPE_Q4_K) {
            size_t r = row_start;
            for (; r + 4 <= row_end; r += 4)
                bdna_ggml_matvec4_q4_k_q8_k_vnni(w + r * row_bytes, row_bytes, x, cols, out + r);
            for (; r < row_end; r++)
                out[r] = bdna_ggml_vec_dot_q4_k_q8_k_vnni(w + r * row_bytes, x, cols);
            return BDNA_OK;
        }
        if (type == BDNA_GGML_TYPE_Q6_K) {
            for (size_t r = row_start; r < row_end; r++)
                out[r] = bdna_ggml_vec_dot_q6_k_q8_k_vnni(w + r * row_bytes, x, cols);
            return BDNA_OK;
        }
        if (type == BDNA_GGML_TYPE_Q5_K) {
            for (size_t r = row_start; r < row_end; r++)
                out[r] = bdna_ggml_vec_dot_q5_k_q8_k_vnni(w + r * row_bytes, x, cols);
            return BDNA_OK;
        }
    }
#endif
#if defined(BDNA_HAVE_AVX2_KERNELS)
    if (m == BDNA_QKERNEL_AVX2_I8 || m == BDNA_QKERNEL_AVX512_VNNI) {
        if (type == BDNA_GGML_TYPE_Q4_K) {
            for (size_t r = row_start; r < row_end; r++)
                out[r] = bdna_ggml_vec_dot_q4_k_q8_k_avx2(w + r * row_bytes, x, cols);
            return BDNA_OK;
        }
        if (type == BDNA_GGML_TYPE_Q6_K) {
            for (size_t r = row_start; r < row_end; r++)
                out[r] = bdna_ggml_vec_dot_q6_k_q8_k_avx2(w + r * row_bytes, x, cols);
            return BDNA_OK;
        }
        if (type == BDNA_GGML_TYPE_Q5_K) {
            for (size_t r = row_start; r < row_end; r++)
                out[r] = bdna_ggml_vec_dot_q5_k_q8_k_avx2(w + r * row_bytes, x, cols);
            return BDNA_OK;
        }
    }
#endif
    (void)m;
    for (size_t r = row_start; r < row_end; r++)
        out[r] = bdna_ggml_vec_dot_q8k_scalar(type, w + r * row_bytes, x, cols);
    return BDNA_OK;
}

bdna_status_t bdna_ggml_matmul_q8k_rows(uint32_t type, const uint8_t* w,
                                        const bdna_ggml_q8_k_t* x_batch,
                                        size_t n_tok, size_t x_stride_blocks,
                                        float* out, size_t out_stride,
                                        size_t row_start, size_t row_end,
                                        size_t cols) {
    uint64_t blck = bdna_ggml_type_block_size(type);
    uint64_t bsz  = bdna_ggml_type_block_bytes(type);
    if (!w || !x_batch || !out || blck == 0 || bsz == 0 || (cols % blck) != 0)
        return BDNA_ERR_INVALID;
    size_t row_bytes = (size_t)((cols / blck) * bsz);
    bdna_qkernel_mode_t m = bdna_ggml_quant_active_mode();

    size_t t = 0;
    for (; t + 4 <= n_tok; t += 4) {
        const bdna_ggml_q8_k_t* x0 = x_batch + (t + 0) * x_stride_blocks;
        const bdna_ggml_q8_k_t* x1 = x_batch + (t + 1) * x_stride_blocks;
        const bdna_ggml_q8_k_t* x2 = x_batch + (t + 2) * x_stride_blocks;
        const bdna_ggml_q8_k_t* x3 = x_batch + (t + 3) * x_stride_blocks;
        float tmp[4];
#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
        if (m == BDNA_QKERNEL_AVX512_VNNI && type == BDNA_GGML_TYPE_Q4_K) {
            for (size_t r = row_start; r < row_end; r++) {
                bdna_ggml_vec_dot4_q4_k_q8_k_vnni(w + r * row_bytes, x0, x1, x2, x3, cols, tmp);
                out[(t + 0) * out_stride + r] = tmp[0];
                out[(t + 1) * out_stride + r] = tmp[1];
                out[(t + 2) * out_stride + r] = tmp[2];
                out[(t + 3) * out_stride + r] = tmp[3];
            }
            continue;
        }
        if (m == BDNA_QKERNEL_AVX512_VNNI && type == BDNA_GGML_TYPE_Q6_K) {
            for (size_t r = row_start; r < row_end; r++) {
                bdna_ggml_vec_dot4_q6_k_q8_k_vnni(w + r * row_bytes, x0, x1, x2, x3, cols, tmp);
                out[(t + 0) * out_stride + r] = tmp[0];
                out[(t + 1) * out_stride + r] = tmp[1];
                out[(t + 2) * out_stride + r] = tmp[2];
                out[(t + 3) * out_stride + r] = tmp[3];
            }
            continue;
        }
#endif
#if defined(BDNA_HAVE_AVX2_KERNELS)
        if ((m == BDNA_QKERNEL_AVX2_I8 || m == BDNA_QKERNEL_AVX512_VNNI) &&
            type == BDNA_GGML_TYPE_Q4_K) {
            for (size_t r = row_start; r < row_end; r++) {
                bdna_ggml_vec_dot4_q4_k_q8_k_avx2(w + r * row_bytes, x0, x1, x2, x3, cols, tmp);
                out[(t + 0) * out_stride + r] = tmp[0];
                out[(t + 1) * out_stride + r] = tmp[1];
                out[(t + 2) * out_stride + r] = tmp[2];
                out[(t + 3) * out_stride + r] = tmp[3];
            }
            continue;
        }
        if ((m == BDNA_QKERNEL_AVX2_I8 || m == BDNA_QKERNEL_AVX512_VNNI) &&
            type == BDNA_GGML_TYPE_Q6_K) {
            for (size_t r = row_start; r < row_end; r++) {
                bdna_ggml_vec_dot4_q6_k_q8_k_avx2(w + r * row_bytes, x0, x1, x2, x3, cols, tmp);
                out[(t + 0) * out_stride + r] = tmp[0];
                out[(t + 1) * out_stride + r] = tmp[1];
                out[(t + 2) * out_stride + r] = tmp[2];
                out[(t + 3) * out_stride + r] = tmp[3];
            }
            continue;
        }
#endif
        (void)m;
        (void)tmp;
        for (size_t r = row_start; r < row_end; r++) {
            const uint8_t* wr = w + r * row_bytes;
            out[(t + 0) * out_stride + r] = bdna_ggml_vec_dot_q8k(type, wr, x0, cols);
            out[(t + 1) * out_stride + r] = bdna_ggml_vec_dot_q8k(type, wr, x1, cols);
            out[(t + 2) * out_stride + r] = bdna_ggml_vec_dot_q8k(type, wr, x2, cols);
            out[(t + 3) * out_stride + r] = bdna_ggml_vec_dot_q8k(type, wr, x3, cols);
        }
    }
    for (; t < n_tok; t++) {
        const bdna_ggml_q8_k_t* xt = x_batch + t * x_stride_blocks;
        float* ot = out + t * out_stride;
        bdna_ggml_matvec_q8k_rows(type, w, xt, ot, row_start, row_end, cols);
    }
    return BDNA_OK;
}
