#include "bdna_qwen_quant.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#include <immintrin.h>

static inline void get_scale_min_k4_vnni(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

static inline void unpack_k4_fast(const uint8_t* p, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t s0, s1, s2;
    __builtin_memcpy(&s0, p, 4);
    __builtin_memcpy(&s1, p + 4, 4);
    __builtin_memcpy(&s2, p + 8, 4);
    uint32_t sc_lo = s0 & 0x3F3F3F3Fu, mn_lo = s1 & 0x3F3F3F3Fu;
    uint32_t sc_hi = (s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2);
    uint32_t mn_hi = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2);
    __builtin_memcpy(sc, &sc_lo, 4); __builtin_memcpy(sc + 4, &sc_hi, 4);
    __builtin_memcpy(mn, &mn_lo, 4); __builtin_memcpy(mn + 4, &mn_hi, 4);
}

static inline int32_t hsum256_vnni_i32(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

/* Pure 256-bit AVX-512VL+VNNI Q4_K x Q8_K: ZERO inserti64x4, ZERO ZMM downclock! */
float bdna_ggml_vec_dot_q4_k_q8_k_vnni(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n) {
    const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        uint8_t sc[8], mn[8];
        unpack_k4_fast(w[i].scales, sc, mn);
        const uint8_t* qp = w[i].qs;
        const int8_t* q8 = x[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int g = 0; g < 4; g++) {
            __m256i qb = _mm256_loadu_si256((const __m256i*)(qp + g * 32));
            __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                                             _mm256_and_si256(qb, m4),
                                             _mm256_loadu_si256((const __m256i*)(q8 + g * 64)));
            __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                                             _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4),
                                             _mm256_loadu_si256((const __m256i*)(q8 + g * 64 + 32)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p0, _mm256_set1_epi32(sc[g * 2])));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p1, _mm256_set1_epi32(sc[g * 2 + 1])));
        }
        const int16_t* bs = x[i].bsums;
        int32_t sm = mn[0]*(bs[0]+bs[1]) + mn[1]*(bs[2]+bs[3]) + mn[2]*(bs[4]+bs[5]) + mn[3]*(bs[6]+bs[7])
                   + mn[4]*(bs[8]+bs[9]) + mn[5]*(bs[10]+bs[11]) + mn[6]*(bs[12]+bs[13]) + mn[7]*(bs[14]+bs[15]);
        sumf += x[i].d * (bdna_ggml_fp16_to_fp32(w[i].d) * (float)hsum256_vnni_i32(sumi)
                        - bdna_ggml_fp16_to_fp32(w[i].dmin) * (float)sm);
    }
    return sumf;
}

void bdna_ggml_vec_dot4_q4_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]) {
    const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        uint8_t sc[8], mn[8];
        unpack_k4_fast(w[i].scales, sc, mn);
        const uint8_t* qp = w[i].qs;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;

        for (int g = 0; g < 4; g++) {
            __m256i qb = _mm256_loadu_si256((const __m256i*)(qp + g * 32));
            __m256i ql = _mm256_and_si256(qb, m4);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            __m256i vs0 = _mm256_set1_epi32(sc[g * 2]);
            __m256i vs1 = _mm256_set1_epi32(sc[g * 2 + 1]);
            int off = g * 64;
            int32_t mm0 = mn[g * 2], mm1 = mn[g * 2 + 1];
            #define DT4(S, X, M) do { \
                __m256i pa = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ql, _mm256_loadu_si256((const __m256i*)((X)[i].qs + off))); \
                __m256i pb = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qh, _mm256_loadu_si256((const __m256i*)((X)[i].qs + off + 32))); \
                (S) = _mm256_add_epi32((S), _mm256_mullo_epi32(pa, vs0)); \
                (S) = _mm256_add_epi32((S), _mm256_mullo_epi32(pb, vs1)); \
                (M) += mm0 * ((X)[i].bsums[g * 4 + 0] + (X)[i].bsums[g * 4 + 1]) \
                     + mm1 * ((X)[i].bsums[g * 4 + 2] + (X)[i].bsums[g * 4 + 3]); \
            } while (0)
            DT4(s0, x0, m0); DT4(s1, x1, m1); DT4(s2, x2, m2); DT4(s3, x3, m3);
            #undef DT4
        }
        float dw = bdna_ggml_fp16_to_fp32(w[i].d);
        float dm = bdna_ggml_fp16_to_fp32(w[i].dmin);
        f0 += x0[i].d * (dw * (float)hsum256_vnni_i32(s0) - dm * (float)m0);
        f1 += x1[i].d * (dw * (float)hsum256_vnni_i32(s1) - dm * (float)m1);
        f2 += x2[i].d * (dw * (float)hsum256_vnni_i32(s2) - dm * (float)m2);
        f3 += x3[i].d * (dw * (float)hsum256_vnni_i32(s3) - dm * (float)m3);
    }
    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}

float bdna_ggml_vec_dot_q5_k_q8_k_vnni(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n) {
    const bdna_ggml_q5_k_t* w = (const bdna_ggml_q5_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* qlp = w[i].qs;
        const __m256i qhv = _mm256_loadu_si256((const __m256i*)w[i].qh);
        const int8_t* q8 = x[i].qs;
        __m512i sumi = _mm512_setzero_si512();
        int32_t sumi_min = 0;
        int is = 0; uint8_t u1 = 1, u2 = 2;

        for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_vnni(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_vnni(is + 1, w[i].scales, &sc2, &m2);
            __m256i qb = _mm256_loadu_si256((const __m256i*)qlp);
            __m256i vu1 = _mm256_set1_epi8((char)u1);
            __m256i vu2 = _mm256_set1_epi8((char)u2);
            __m256i v16 = _mm256_set1_epi8(16);
            __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, vu1), vu1), v16);
            __m256i h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, vu2), vu2), v16);
            __m256i ql = _mm256_or_si256(_mm256_and_si256(qb, m4), h1);
            __m256i qh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m4), h2);
            __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(ql), qh, 1);
            __m512i x64 = _mm512_loadu_si512((const __m512i*)q8);
            __m512i sc_vec = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32((int32_t)sc1)),
                _mm256_set1_epi32((int32_t)sc2), 1);
            __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(prod, sc_vec));
            sumi_min += (int32_t)m1 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1])
                      + (int32_t)m2 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
            qlp += 32; q8 += 64; is += 2;
            u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
        }
        sumf += x[i].d * (bdna_ggml_fp16_to_fp32(w[i].d) * (float)_mm512_reduce_add_epi32(sumi)
                        - bdna_ggml_fp16_to_fp32(w[i].dmin) * (float)sumi_min);
    }
    return sumf;
}

float bdna_ggml_vec_dot_q6_k_q8_k_vnni(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n) {
    const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m2 = _mm512_set1_epi8(0x03);
    float sumf = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t* sc = w[i].scales;
        const int8_t* q8 = x[i].qs;
        const int16_t* bs = x[i].bsums;
        __m512i sumi = _mm512_setzero_si512();
        int32_t sum_b = 0;

        for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
            /* 64-byte load covers q1+q2 (lo) and q3+q4 (hi)! */
            __m512i qlv = _mm512_loadu_si512((const __m512i*)ql);
            __m256i qh256 = _mm256_loadu_si256((const __m256i*)qh);
            __m512i qhv_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256),
                                                _mm256_srli_epi16(qh256, 2), 1);
            __m512i qhv_hi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)),
                                                _mm256_srli_epi16(qh256, 6), 1);

            __m512i q12 = _mm512_or_si512(_mm512_and_si512(qlv, m4),
                                          _mm512_slli_epi16(_mm512_and_si512(qhv_lo, m2), 4));
            __m512i q34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
                                          _mm512_slli_epi16(_mm512_and_si512(qhv_hi, m2), 4));

            /* Broadcast each 16-elem scale to its 4 int32 lanes in the 512-bit vector! */
            __m512i sc03 = _mm512_set_epi32(
                sc[3], sc[3], sc[3], sc[3], sc[2], sc[2], sc[2], sc[2],
                sc[1], sc[1], sc[1], sc[1], sc[0], sc[0], sc[0], sc[0]);
            __m512i sc47 = _mm512_set_epi32(
                sc[7], sc[7], sc[7], sc[7], sc[6], sc[6], sc[6], sc[6],
                sc[5], sc[5], sc[5], sc[5], sc[4], sc[4], sc[4], sc[4]);

            __m512i p12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q12,
                                              _mm512_loadu_si512((const __m512i*)(q8)));
            __m512i p34 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q34,
                                              _mm512_loadu_si512((const __m512i*)(q8 + 64)));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p12, sc03));
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p34, sc47));

            sum_b += (int32_t)sc[0]*bs[0] + (int32_t)sc[1]*bs[1]
                   + (int32_t)sc[2]*bs[2] + (int32_t)sc[3]*bs[3]
                   + (int32_t)sc[4]*bs[4] + (int32_t)sc[5]*bs[5]
                   + (int32_t)sc[6]*bs[6] + (int32_t)sc[7]*bs[7];

            q8 += 128; ql += 64; qh += 32; sc += 8; bs += 8;
        }
        sumf += x[i].d * bdna_ggml_fp16_to_fp32(w[i].d)
              * (float)(_mm512_reduce_add_epi32(sumi) - 32 * sum_b);
    }
    return sumf;
}

void bdna_ggml_vec_dot4_q6_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]) {
    const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m2 = _mm512_set1_epi8(0x03);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t* sc = w[i].scales;
        __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
        __m512i s2 = _mm512_setzero_si512(), s3 = _mm512_setzero_si512();
        int32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;

        for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
            __m512i qlv = _mm512_loadu_si512((const __m512i*)ql);
            __m256i qh256 = _mm256_loadu_si256((const __m256i*)qh);
            __m512i qhv_lo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256),
                                                _mm256_srli_epi16(qh256, 2), 1);
            __m512i qhv_hi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)),
                                                _mm256_srli_epi16(qh256, 6), 1);
            __m512i q12 = _mm512_or_si512(_mm512_and_si512(qlv, m4),
                                          _mm512_slli_epi16(_mm512_and_si512(qhv_lo, m2), 4));
            __m512i q34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4),
                                          _mm512_slli_epi16(_mm512_and_si512(qhv_hi, m2), 4));
            __m512i sc03 = _mm512_set_epi32(
                sc[3], sc[3], sc[3], sc[3], sc[2], sc[2], sc[2], sc[2],
                sc[1], sc[1], sc[1], sc[1], sc[0], sc[0], sc[0], sc[0]);
            __m512i sc47 = _mm512_set_epi32(
                sc[7], sc[7], sc[7], sc[7], sc[6], sc[6], sc[6], sc[6],
                sc[5], sc[5], sc[5], sc[5], sc[4], sc[4], sc[4], sc[4]);

            #define DO_Q6_VNNI4(S, B, X) do { \
                const int8_t* xp = X[i].qs + half; \
                const int16_t* bsp = X[i].bsums + (half / 16); \
                __m512i p12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q12, _mm512_loadu_si512((const __m512i*)xp)); \
                __m512i p34 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q34, _mm512_loadu_si512((const __m512i*)(xp + 64))); \
                S = _mm512_add_epi32(S, _mm512_mullo_epi32(p12, sc03)); \
                S = _mm512_add_epi32(S, _mm512_mullo_epi32(p34, sc47)); \
                B += (int32_t)sc[0]*bsp[0] + (int32_t)sc[1]*bsp[1] + (int32_t)sc[2]*bsp[2] + (int32_t)sc[3]*bsp[3] \
                   + (int32_t)sc[4]*bsp[4] + (int32_t)sc[5]*bsp[5] + (int32_t)sc[6]*bsp[6] + (int32_t)sc[7]*bsp[7]; \
            } while (0)
            DO_Q6_VNNI4(s0, b0, x0);
            DO_Q6_VNNI4(s1, b1, x1);
            DO_Q6_VNNI4(s2, b2, x2);
            DO_Q6_VNNI4(s3, b3, x3);
            #undef DO_Q6_VNNI4

            ql += 64; qh += 32; sc += 8;
        }
        float dw = bdna_ggml_fp16_to_fp32(w[i].d);
        f0 += x0[i].d * dw * (float)(_mm512_reduce_add_epi32(s0) - 32 * b0);
        f1 += x1[i].d * dw * (float)(_mm512_reduce_add_epi32(s1) - 32 * b1);
        f2 += x2[i].d * dw * (float)(_mm512_reduce_add_epi32(s2) - 32 * b2);
        f3 += x3[i].d * dw * (float)(_mm512_reduce_add_epi32(s3) - 32 * b3);
    }
    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}

/* ==== HELIX 2.1: Multi-row weight-stationary GEMV (4 rows per x load!) ==== */

void bdna_ggml_matvec4_q4_k_q8_k_vnni(const uint8_t* w, size_t row_bytes,
                                      const bdna_ggml_q8_k_t* x,
                                      size_t n, float out[4]) {
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const int8_t* q8 = x[i].qs;
        const int16_t* bs = x[i].bsums;
        int32_t bp0 = bs[0]+bs[1], bp1 = bs[2]+bs[3], bp2 = bs[4]+bs[5], bp3 = bs[6]+bs[7],
                bp4 = bs[8]+bs[9], bp5 = bs[10]+bs[11], bp6 = bs[12]+bs[13], bp7 = bs[14]+bs[15];
        float dx = x[i].d;
        __m256i x0 = _mm256_loadu_si256((const __m256i*)(q8)),       x1 = _mm256_loadu_si256((const __m256i*)(q8 + 32)),
                x2 = _mm256_loadu_si256((const __m256i*)(q8 + 64)),  x3 = _mm256_loadu_si256((const __m256i*)(q8 + 96)),
                x4 = _mm256_loadu_si256((const __m256i*)(q8 + 128)), x5 = _mm256_loadu_si256((const __m256i*)(q8 + 160)),
                x6 = _mm256_loadu_si256((const __m256i*)(q8 + 192)), x7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        #define R4(RR, FF) do { \
            const bdna_ggml_q4_k_t* wr = (const bdna_ggml_q4_k_t*)(w + (RR) * row_bytes) + i; \
            uint8_t sc[8], mn[8]; unpack_k4_fast(wr->scales, sc, mn); \
            const uint8_t* qp = wr->qs; \
            __m256i qb0 = _mm256_loadu_si256((const __m256i*)(qp)),      qb1 = _mm256_loadu_si256((const __m256i*)(qp + 32)), \
                    qb2 = _mm256_loadu_si256((const __m256i*)(qp + 64)), qb3 = _mm256_loadu_si256((const __m256i*)(qp + 96)); \
            __m256i s = _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb0, m4), x0), _mm256_set1_epi32(sc[0])); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb0, 4), m4), x1), _mm256_set1_epi32(sc[1]))); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb1, m4), x2), _mm256_set1_epi32(sc[2]))); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m4), x3), _mm256_set1_epi32(sc[3]))); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb2, m4), x4), _mm256_set1_epi32(sc[4]))); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m4), x5), _mm256_set1_epi32(sc[5]))); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb3, m4), x6), _mm256_set1_epi32(sc[6]))); \
            s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb3, 4), m4), x7), _mm256_set1_epi32(sc[7]))); \
            int32_t sm = mn[0]*bp0 + mn[1]*bp1 + mn[2]*bp2 + mn[3]*bp3 + mn[4]*bp4 + mn[5]*bp5 + mn[6]*bp6 + mn[7]*bp7; \
            (FF) += dx * (bdna_ggml_fp16_to_fp32(wr->d) * (float)hsum256_vnni_i32(s) - bdna_ggml_fp16_to_fp32(wr->dmin) * (float)sm); \
        } while (0)
        R4(0, f0); R4(1, f1); R4(2, f2); R4(3, f3);
        #undef R4
    }
    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}

void bdna_ggml_matvec4_q6_k_q8_k_vnni(const uint8_t* w, size_t row_bytes,
                                      const bdna_ggml_q8_k_t* x,
                                      size_t n, float out[4]) {
    const bdna_ggml_q6_k_t* w0 = (const bdna_ggml_q6_k_t*)(w + 0 * row_bytes);
    const bdna_ggml_q6_k_t* w1 = (const bdna_ggml_q6_k_t*)(w + 1 * row_bytes);
    const bdna_ggml_q6_k_t* w2 = (const bdna_ggml_q6_k_t*)(w + 2 * row_bytes);
    const bdna_ggml_q6_k_t* w3 = (const bdna_ggml_q6_k_t*)(w + 3 * row_bytes);
    size_t nb = n / BDNA_GGML_QK_K;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m2 = _mm512_set1_epi8(0x03);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        if (i + 2 < nb) {
            _mm_prefetch((const char*)(w0 + i + 2), _MM_HINT_T0);
            _mm_prefetch((const char*)(w1 + i + 2), _MM_HINT_T0);
            _mm_prefetch((const char*)(w2 + i + 2), _MM_HINT_T0);
            _mm_prefetch((const char*)(w3 + i + 2), _MM_HINT_T0);
        }
        const __m512i x0 = _mm512_loadu_si512((const __m512i*)(x[i].qs +   0));
        const __m512i x1 = _mm512_loadu_si512((const __m512i*)(x[i].qs +  64));
        const __m512i x2 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 128));
        const __m512i x3 = _mm512_loadu_si512((const __m512i*)(x[i].qs + 192));
        const int16_t* bs = x[i].bsums;
        float dx = x[i].d;

        #define ACC_Q6_ROW4(W, F) do { \
            const uint8_t* ql = (W)[i].ql; const uint8_t* qh = (W)[i].qh; const int8_t* sc = (W)[i].scales; \
            __m512i si = _mm512_setzero_si512(); int32_t sb = 0; \
            const __m512i xa[2] = { x0, x2 }; const __m512i xb[2] = { x1, x3 }; \
            for (int half = 0; half < 2; half++) { \
                __m512i qlv = _mm512_loadu_si512((const __m512i*)(ql + half * 64)); \
                __m256i qh256 = _mm256_loadu_si256((const __m256i*)(qh + half * 32)); \
                __m512i qhlo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256), _mm256_srli_epi16(qh256, 2), 1); \
                __m512i qhhi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)), _mm256_srli_epi16(qh256, 6), 1); \
                __m512i q12 = _mm512_or_si512(_mm512_and_si512(qlv, m4), _mm512_slli_epi16(_mm512_and_si512(qhlo, m2), 4)); \
                __m512i q34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4), _mm512_slli_epi16(_mm512_and_si512(qhhi, m2), 4)); \
                const int8_t* s = sc + half * 8; const int16_t* b = bs + half * 8; \
                __m512i sc03 = _mm512_set_epi32(s[3],s[3],s[3],s[3],s[2],s[2],s[2],s[2],s[1],s[1],s[1],s[1],s[0],s[0],s[0],s[0]); \
                __m512i sc47 = _mm512_set_epi32(s[7],s[7],s[7],s[7],s[6],s[6],s[6],s[6],s[5],s[5],s[5],s[5],s[4],s[4],s[4],s[4]); \
                si = _mm512_add_epi32(si, _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), q12, xa[half]), sc03)); \
                si = _mm512_add_epi32(si, _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), q34, xb[half]), sc47)); \
                sb += (int32_t)s[0]*b[0]+(int32_t)s[1]*b[1]+(int32_t)s[2]*b[2]+(int32_t)s[3]*b[3] \
                    + (int32_t)s[4]*b[4]+(int32_t)s[5]*b[5]+(int32_t)s[6]*b[6]+(int32_t)s[7]*b[7]; \
            } \
            (F) += dx * bdna_ggml_fp16_to_fp32((W)[i].d) * (float)(_mm512_reduce_add_epi32(si) - 32 * sb); \
        } while (0)
        ACC_Q6_ROW4(w0, f0);
        ACC_Q6_ROW4(w1, f1);
        ACC_Q6_ROW4(w2, f2);
        ACC_Q6_ROW4(w3, f3);
        #undef ACC_Q6_ROW4
    }
    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}

/* ==== HELIX 2.1: 8-token batched weight-stationary prefill GEMM! ==== */

void bdna_ggml_vec_dot8_q4_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x_batch,
                                       size_t x_stride_blocks,
                                       size_t n, float out[8]) {
    const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float f[8] = {0};

    for (size_t i = 0; i < nb; i++) {
        if (i + 2 < nb) _mm_prefetch((const char*)(w + i + 2), _MM_HINT_T0);
        uint8_t sc[8], mn[8];
        unpack_k4_fast(w[i].scales, sc, mn);
        __m512i s[8]; int32_t mm[8] = {0};
        for (int t = 0; t < 8; t++) s[t] = _mm512_setzero_si512();
        const uint8_t* qp = w[i].qs;

        for (int g = 0; g < 4; g++) {
            __m256i qb = _mm256_loadu_si256((const __m256i*)(qp + g * 32));
            __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb, m4)),
                                             _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4), 1);
            __m512i scv = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32((int32_t)sc[g * 2])),
                _mm256_set1_epi32((int32_t)sc[g * 2 + 1]), 1);
            int off = g * 64;
            int32_t m1 = (int32_t)mn[g * 2], m2 = (int32_t)mn[g * 2 + 1];
            for (int t = 0; t < 8; t++) {
                const bdna_ggml_q8_k_t* xt = x_batch + (size_t)t * x_stride_blocks + i;
                __m512i x64 = _mm512_loadu_si512((const __m512i*)(xt->qs + off));
                s[t] = _mm512_add_epi32(s[t], _mm512_mullo_epi32(
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64), scv));
                mm[t] += m1 * (xt->bsums[g * 4 + 0] + xt->bsums[g * 4 + 1])
                       + m2 * (xt->bsums[g * 4 + 2] + xt->bsums[g * 4 + 3]);
            }
        }
        float dw = bdna_ggml_fp16_to_fp32(w[i].d);
        float dm = bdna_ggml_fp16_to_fp32(w[i].dmin);
        for (int t = 0; t < 8; t++) {
            float dx = x_batch[(size_t)t * x_stride_blocks + i].d;
            f[t] += dx * (dw * (float)_mm512_reduce_add_epi32(s[t]) - dm * (float)mm[t]);
        }
    }
    for (int t = 0; t < 8; t++) out[t] = f[t];
}

void bdna_ggml_vec_dot8_q6_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x_batch,
                                       size_t x_stride_blocks,
                                       size_t n, float out[8]) {
    const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i m2 = _mm512_set1_epi8(0x03);
    float f[8] = {0};

    for (size_t i = 0; i < nb; i++) {
        if (i + 2 < nb) _mm_prefetch((const char*)(w + i + 2), _MM_HINT_T0);
        __m512i s[8]; int32_t b[8] = {0};
        for (int t = 0; t < 8; t++) s[t] = _mm512_setzero_si512();

        for (int half = 0; half < 2; half++) {
            __m512i qlv = _mm512_loadu_si512((const __m512i*)(w[i].ql + half * 64));
            __m256i qh256 = _mm256_loadu_si256((const __m256i*)(w[i].qh + half * 32));
            __m512i qhlo = _mm512_inserti64x4(_mm512_castsi256_si512(qh256), _mm256_srli_epi16(qh256, 2), 1);
            __m512i qhhi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(qh256, 4)), _mm256_srli_epi16(qh256, 6), 1);
            __m512i q12 = _mm512_or_si512(_mm512_and_si512(qlv, m4), _mm512_slli_epi16(_mm512_and_si512(qhlo, m2), 4));
            __m512i q34 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(qlv, 4), m4), _mm512_slli_epi16(_mm512_and_si512(qhhi, m2), 4));
            const int8_t* sc = w[i].scales + half * 8;
            __m512i sc03 = _mm512_set_epi32(sc[3],sc[3],sc[3],sc[3],sc[2],sc[2],sc[2],sc[2],sc[1],sc[1],sc[1],sc[1],sc[0],sc[0],sc[0],sc[0]);
            __m512i sc47 = _mm512_set_epi32(sc[7],sc[7],sc[7],sc[7],sc[6],sc[6],sc[6],sc[6],sc[5],sc[5],sc[5],sc[5],sc[4],sc[4],sc[4],sc[4]);
            int off = half * 128;
            int boff = half * 8;
            for (int t = 0; t < 8; t++) {
                const bdna_ggml_q8_k_t* xt = x_batch + (size_t)t * x_stride_blocks + i;
                const int8_t* xp = xt->qs + off;
                const int16_t* bp = xt->bsums + boff;
                s[t] = _mm512_add_epi32(s[t], _mm512_mullo_epi32(
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), q12, _mm512_loadu_si512((const __m512i*)xp)), sc03));
                s[t] = _mm512_add_epi32(s[t], _mm512_mullo_epi32(
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), q34, _mm512_loadu_si512((const __m512i*)(xp + 64))), sc47));
                b[t] += (int32_t)sc[0]*bp[0]+(int32_t)sc[1]*bp[1]+(int32_t)sc[2]*bp[2]+(int32_t)sc[3]*bp[3]
                      + (int32_t)sc[4]*bp[4]+(int32_t)sc[5]*bp[5]+(int32_t)sc[6]*bp[6]+(int32_t)sc[7]*bp[7];
            }
        }
        float dw = bdna_ggml_fp16_to_fp32(w[i].d);
        for (int t = 0; t < 8; t++) {
            float dx = x_batch[(size_t)t * x_stride_blocks + i].d;
            f[t] += dx * dw * (float)(_mm512_reduce_add_epi32(s[t]) - 32 * b[t]);
        }
    }
    for (int t = 0; t < 8; t++) out[t] = f[t];
}
#endif
