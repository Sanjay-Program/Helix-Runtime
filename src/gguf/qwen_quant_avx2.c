#include "bdna_qwen_quant.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

static inline void get_scale_min_k4_avx(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

/* ---- Vectorized AVX2 Q8_K activation quantizer (exact lrintf RNE parity!) ---- */

void bdna_ggml_quantize_row_q8_k_avx2(const float* src, bdna_ggml_q8_k_t* dst, size_t n) {
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i vmin = _mm256_set1_epi32(-128);
    const __m256i vmax = _mm256_set1_epi32(127);

    for (size_t i = 0; i < nb; i++) {
        const float* x = src + i * BDNA_GGML_QK_K;
        __m256 vmax_a = _mm256_setzero_ps();
        for (int j = 0; j < BDNA_GGML_QK_K; j += 8) {
            __m256 v = _mm256_loadu_ps(x + j);
            vmax_a = _mm256_max_ps(vmax_a, _mm256_andnot_ps(sign_mask, v));
        }
        /* Horizontal max */
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax_a), _mm256_extractf128_ps(vmax_a, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        float amax = _mm_cvtss_f32(m128);
        if (amax == 0.0f) {
            dst[i].d = 0.0f;
            __builtin_memset(dst[i].qs, 0, BDNA_GGML_QK_K);
            __builtin_memset(dst[i].bsums, 0, sizeof(dst[i].bsums));
            continue;
        }
        /* Find signed max_val matching scalar tie-breaking (first occurrence of amax). */
        float max_val = 0.0f;
        for (int j = 0; j < BDNA_GGML_QK_K; j++) {
            float ax = x[j] < 0.0f ? -x[j] : x[j];
            if (ax == amax) { max_val = x[j]; break; }
        }
        float iscale = -127.0f / max_val;
        dst[i].d = 1.0f / iscale;
        __m256 vis = _mm256_set1_ps(iscale);

        int8_t* qs = dst[i].qs;
        int16_t* bs = dst[i].bsums;
        for (int g = 0; g < 8; g++) {
            int off = g * 32;
            __m256i i0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off +  0), vis))));
            __m256i i1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off +  8), vis))));
            __m256i i2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 16), vis))));
            __m256i i3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + off + 24), vis))));

            /* Fix lane order after packs_epi32/packs_epi16 */
            __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            __m256i q32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256((__m256i*)(qs + off), q32);

            /* Compute bsums[g*2] (first 16 bytes) and bsums[g*2+1] (last 16 bytes) */
            __m256i s16 = _mm256_maddubs_epi16(ones_u8, q32); /* 16 signed int16 pair sums */
            __m128i lo = _mm256_castsi256_si128(s16);
            __m128i hi = _mm256_extracti128_si256(s16, 1);
            lo = _mm_add_epi16(lo, _mm_srli_si128(lo, 8));
            lo = _mm_add_epi16(lo, _mm_srli_si128(lo, 4));
            lo = _mm_add_epi16(lo, _mm_srli_si128(lo, 2));
            hi = _mm_add_epi16(hi, _mm_srli_si128(hi, 8));
            hi = _mm_add_epi16(hi, _mm_srli_si128(hi, 4));
            hi = _mm_add_epi16(hi, _mm_srli_si128(hi, 2));
            bs[g * 2 + 0] = (int16_t)_mm_extract_epi16(lo, 0);
            bs[g * 2 + 1] = (int16_t)_mm_extract_epi16(hi, 0);
        }
    }
}

/* ---- Existing F32 dot products (kept for benchmarking & fallback) ---- */

float bdna_ggml_vec_dot_f32_f32_avx2(const void* w_row, const float* x, size_t n) {
    const float* w = (const float*)w_row;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),     _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8)
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc0);
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
}

float bdna_ggml_vec_dot_f16_f32_avx2(const void* w_row, const float* x, size_t n) {
#if defined(__F16C__)
    const uint16_t* w = (const uint16_t*)w_row;
    __m256 acc = _mm256_setzero_ps(); size_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + i))),
                              _mm256_loadu_ps(x + i), acc);
    float sum = hsum256_ps(acc);
    for (; i < n; i++) sum += bdna_ggml_fp16_to_fp32(w[i]) * x[i];
    return sum;
#else
    return bdna_ggml_vec_dot_f32_scalar(BDNA_GGML_TYPE_F16, w_row, x, n);
#endif
}

float bdna_ggml_vec_dot_q8_0_f32_avx2(const void* w_row, const float* x, size_t n) {
    const bdna_ggml_q8_0_t* w = (const bdna_ggml_q8_0_t*)w_row;
    size_t nb = n / 32; __m256 total = _mm256_setzero_ps();
    for (size_t i = 0; i < nb; i++) {
        __m256 vd = _mm256_set1_ps(bdna_ggml_fp16_to_fp32(w[i].d));
        const int8_t* qs = w[i].qs; const float* xp = x + i * 32;
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + k))));
            acc = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xp + k), acc);
        }
        total = _mm256_fmadd_ps(vd, acc, total);
    }
    return hsum256_ps(total);
}

float bdna_ggml_vec_dot_q4_k_f32_avx2(const void* w_row, const float* x, size_t n) {
    const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    float total = 0.0f;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t* q = w[i].qs; const float* xp = x + i * BDNA_GGML_QK_K;
        float d = bdna_ggml_fp16_to_fp32(w[i].d), dmin = bdna_ggml_fp16_to_fp32(w[i].dmin);
        __m256 vacc = _mm256_setzero_ps(), vmsum = _mm256_setzero_ps();
        int is = 0;
        for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_avx(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_avx(is + 1, w[i].scales, &sc2, &m2);
            __m256 s1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), sx2 = _mm256_setzero_ps();
            for (int l = 0; l < 32; l += 8) {
                __m128i qb = _mm_loadl_epi64((const __m128i*)(q + l));
                __m256 fl = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(qb, low_mask)));
                __m256 fh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(qb, 4), low_mask)));
                __m256 x1 = _mm256_loadu_ps(xp + l), x2 = _mm256_loadu_ps(xp + l + 32);
                s1 = _mm256_fmadd_ps(fl, x1, s1); sx1 = _mm256_add_ps(sx1, x1);
                s2 = _mm256_fmadd_ps(fh, x2, s2); sx2 = _mm256_add_ps(sx2, x2);
            }
            vacc = _mm256_fmadd_ps(_mm256_set1_ps((float)sc1), s1, vacc);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps((float)sc2), s2, vacc);
            vmsum = _mm256_fmadd_ps(_mm256_set1_ps((float)m1), sx1, vmsum);
            vmsum = _mm256_fmadd_ps(_mm256_set1_ps((float)m2), sx2, vmsum);
            q += 32; xp += 64; is += 2;
        }
        total += d * hsum256_ps(vacc) - dmin * hsum256_ps(vmsum);
    }
    return total;
}

float bdna_ggml_vec_dot_q6_k_f32_avx2(const void* w_row, const float* x, size_t n) {
    const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m128i m_lo = _mm_set1_epi8(0x0F), m_2 = _mm_set1_epi8(0x03);
    const __m256i v32 = _mm256_set1_epi32(32);
    float total = 0.0f;
    for (size_t i = 0; i < nb; i++) {
        float d = bdna_ggml_fp16_to_fp32(w[i].d);
        const uint8_t* ql = w[i].ql; const uint8_t* qh = w[i].qh;
        const int8_t* sc = w[i].scales; const float* xp = x + i * BDNA_GGML_QK_K;
        __m256 bacc = _mm256_setzero_ps();
        for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
            for (int l = 0; l < 32; l += 8) {
                int is = l / 16;
                __m128i ql0 = _mm_loadl_epi64((const __m128i*)(ql + l));
                __m128i ql1 = _mm_loadl_epi64((const __m128i*)(ql + l + 32));
                __m128i qhb = _mm_loadl_epi64((const __m128i*)(qh + l));
                __m256 q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(
                    _mm_or_si128(_mm_and_si128(ql0, m_lo), _mm_slli_epi16(_mm_and_si128(qhb, m_2), 4))), v32));
                __m256 q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(
                    _mm_or_si128(_mm_and_si128(ql1, m_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 2), m_2), 4))), v32));
                __m256 q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 4), m_2), 4))), v32));
                __m256 q4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m_lo), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhb, 6), m_2), 4))), v32));
                bacc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps((float)sc[is + 0]), q1), _mm256_loadu_ps(xp + l +  0), bacc);
                bacc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps((float)sc[is + 2]), q2), _mm256_loadu_ps(xp + l + 32), bacc);
                bacc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps((float)sc[is + 4]), q3), _mm256_loadu_ps(xp + l + 64), bacc);
                bacc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps((float)sc[is + 6]), q4), _mm256_loadu_ps(xp + l + 96), bacc);
            }
            xp += 128; ql += 64; qh += 32; sc += 8;
        }
        total += d * hsum256_ps(bacc);
    }
    return total;
}

/* ---- Direct integer AVX2 maddubs kernels (Q8_K activations!) ---- */

float bdna_ggml_vec_dot_q4_k_q8_k_avx2(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n) {
    const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* q = w[i].qs;
        const int8_t* q8 = x[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        int32_t sumi_min = 0;
        int is = 0;

        for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_avx(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_avx(is + 1, w[i].scales, &sc2, &m2);

            __m256i qb = _mm256_loadu_si256((const __m256i*)q);
            __m256i ql = _mm256_and_si256(qb, m4);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);

            __m256i x1 = _mm256_loadu_si256((const __m256i*)(q8));
            __m256i x2 = _mm256_loadu_si256((const __m256i*)(q8 + 32));

            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, x1), ones);
            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, x2), ones);
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p1, _mm256_set1_epi32((int32_t)sc1)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p2, _mm256_set1_epi32((int32_t)sc2)));

            sumi_min += (int32_t)m1 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1])
                      + (int32_t)m2 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);

            q += 32; q8 += 64; is += 2;
        }
        sumf += x[i].d * (bdna_ggml_fp16_to_fp32(w[i].d) * (float)hsum256_epi32(sumi)
                        - bdna_ggml_fp16_to_fp32(w[i].dmin) * (float)sumi_min);
    }
    return sumf;
}

void bdna_ggml_vec_dot4_q4_k_q8_k_avx2(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]) {
    const bdna_ggml_q4_k_t* w = (const bdna_ggml_q4_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* q = w[i].qs;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        int is = 0;
        for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
            uint8_t sc1, mm1, sc2, mm2;
            get_scale_min_k4_avx(is + 0, w[i].scales, &sc1, &mm1);
            get_scale_min_k4_avx(is + 1, w[i].scales, &sc2, &mm2);
            __m256i vsc1 = _mm256_set1_epi32((int32_t)sc1);
            __m256i vsc2 = _mm256_set1_epi32((int32_t)sc2);

            __m256i qb = _mm256_loadu_si256((const __m256i*)q);
            __m256i ql = _mm256_and_si256(qb, m4);
            __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);

            #define DO_TOK(S, X, M) do { \
                __m256i xa = _mm256_loadu_si256((const __m256i*)(X[i].qs + j)); \
                __m256i xb = _mm256_loadu_si256((const __m256i*)(X[i].qs + j + 32)); \
                __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, xa), ones); \
                __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, xb), ones); \
                S = _mm256_add_epi32(S, _mm256_mullo_epi32(pa, vsc1)); \
                S = _mm256_add_epi32(S, _mm256_mullo_epi32(pb, vsc2)); \
                M += (int32_t)mm1 * (X[i].bsums[is * 2 + 0] + X[i].bsums[is * 2 + 1]) \
                   + (int32_t)mm2 * (X[i].bsums[is * 2 + 2] + X[i].bsums[is * 2 + 3]); \
            } while (0)
            DO_TOK(s0, x0, m0);
            DO_TOK(s1, x1, m1);
            DO_TOK(s2, x2, m2);
            DO_TOK(s3, x3, m3);
            #undef DO_TOK

            q += 32; is += 2;
        }
        float dw = bdna_ggml_fp16_to_fp32(w[i].d);
        float dm = bdna_ggml_fp16_to_fp32(w[i].dmin);
        f0 += x0[i].d * (dw * (float)hsum256_epi32(s0) - dm * (float)m0);
        f1 += x1[i].d * (dw * (float)hsum256_epi32(s1) - dm * (float)m1);
        f2 += x2[i].d * (dw * (float)hsum256_epi32(s2) - dm * (float)m2);
        f3 += x3[i].d * (dw * (float)hsum256_epi32(s3) - dm * (float)m3);
    }
    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}

float bdna_ggml_vec_dot_q5_k_q8_k_avx2(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n) {
    const bdna_ggml_q5_k_t* w = (const bdna_ggml_q5_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* qlp = w[i].qs;
        const __m256i qhv = _mm256_loadu_si256((const __m256i*)w[i].qh);
        const int8_t* q8 = x[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        int32_t sumi_min = 0;
        int is = 0; uint8_t u1 = 1, u2 = 2;

        for (int j = 0; j < BDNA_GGML_QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_avx(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_avx(is + 1, w[i].scales, &sc2, &m2);
            __m256i qb = _mm256_loadu_si256((const __m256i*)qlp);
            __m256i vu1 = _mm256_set1_epi8((char)u1);
            __m256i vu2 = _mm256_set1_epi8((char)u2);
            __m256i v16 = _mm256_set1_epi8(16);
            __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, vu1), vu1), v16);
            __m256i h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, vu2), vu2), v16);
            __m256i ql = _mm256_or_si256(_mm256_and_si256(qb, m4), h1);
            __m256i qh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qb, 4), m4), h2);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, _mm256_loadu_si256((const __m256i*)q8)), ones);
            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, _mm256_loadu_si256((const __m256i*)(q8 + 32))), ones);
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p1, _mm256_set1_epi32((int32_t)sc1)));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p2, _mm256_set1_epi32((int32_t)sc2)));
            sumi_min += (int32_t)m1 * (x[i].bsums[is * 2 + 0] + x[i].bsums[is * 2 + 1])
                      + (int32_t)m2 * (x[i].bsums[is * 2 + 2] + x[i].bsums[is * 2 + 3]);
            qlp += 32; q8 += 64; is += 2;
            u1 = (uint8_t)(u1 << 2); u2 = (uint8_t)(u2 << 2);
        }
        sumf += x[i].d * (bdna_ggml_fp16_to_fp32(w[i].d) * (float)hsum256_epi32(sumi)
                        - bdna_ggml_fp16_to_fp32(w[i].dmin) * (float)sumi_min);
    }
    return sumf;
}

static inline int32_t hsum128_epi32(__m128i lo) {
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

float bdna_ggml_vec_dot_q6_k_q8_k_avx2(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n) {
    const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m128i ones128 = _mm_set1_epi16(1);
    float sumf = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t* sc = w[i].scales;
        const int8_t* q8 = x[i].qs;
        const int16_t* bs = x[i].bsums;
        int32_t sumi = 0, sum_b = 0;

        for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
            __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql));
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            __m256i qhb = _mm256_loadu_si256((const __m256i*)(qh));

            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(qhb, m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 2), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 4), m2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 6), m2), 4));

            __m256i p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)(q8 +  0)));
            __m256i p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*)(q8 + 32)));
            __m256i p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*)(q8 + 64)));
            __m256i p4 = _mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i*)(q8 + 96)));

            /* Each 256-bit reg holds two 16-elem halves (lo128 -> sc[0], hi128 -> sc[1]). */
            #define ACC_Q6_PAIR(P, K) do { \
                int32_t dlo = hsum128_epi32(_mm_madd_epi16(_mm256_castsi256_si128(P), ones128)); \
                int32_t dhi = hsum128_epi32(_mm_madd_epi16(_mm256_extracti128_si256(P, 1), ones128)); \
                sumi += (int32_t)sc[(K)] * dlo + (int32_t)sc[(K) + 1] * dhi; \
                sum_b += (int32_t)sc[(K)] * bs[(K)] + (int32_t)sc[(K) + 1] * bs[(K) + 1]; \
            } while (0)
            ACC_Q6_PAIR(p1, 0);
            ACC_Q6_PAIR(p2, 2);
            ACC_Q6_PAIR(p3, 4);
            ACC_Q6_PAIR(p4, 6);
            #undef ACC_Q6_PAIR

            q8 += 128; ql += 64; qh += 32; sc += 8; bs += 8;
        }
        sumf += x[i].d * bdna_ggml_fp16_to_fp32(w[i].d) * (float)(sumi - 32 * sum_b);
    }
    return sumf;
}

void bdna_ggml_vec_dot4_q6_k_q8_k_avx2(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]) {
    const bdna_ggml_q6_k_t* w = (const bdna_ggml_q6_k_t*)w_row;
    size_t nb = n / BDNA_GGML_QK_K;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m128i ones128 = _mm_set1_epi16(1);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t* ql = w[i].ql;
        const uint8_t* qh = w[i].qh;
        const int8_t* sc = w[i].scales;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;

        for (int half = 0; half < BDNA_GGML_QK_K; half += 128) {
            __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql));
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            __m256i qhb = _mm256_loadu_si256((const __m256i*)(qh));
            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(qhb, m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 2), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 4), m2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 6), m2), 4));

            #define DO_Q6_TOK(S, B, X) do { \
                const int8_t* xp = X[i].qs + half; \
                const int16_t* bsp = X[i].bsums + (half / 16); \
                __m256i p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)(xp +  0))); \
                __m256i p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*)(xp + 32))); \
                __m256i p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*)(xp + 64))); \
                __m256i p4 = _mm256_maddubs_epi16(q4, _mm256_loadu_si256((const __m256i*)(xp + 96))); \
                S += (int32_t)sc[0] * hsum128_epi32(_mm_madd_epi16(_mm256_castsi256_si128(p1), ones128)) \
                   + (int32_t)sc[1] * hsum128_epi32(_mm_madd_epi16(_mm256_extracti128_si256(p1, 1), ones128)) \
                   + (int32_t)sc[2] * hsum128_epi32(_mm_madd_epi16(_mm256_castsi256_si128(p2), ones128)) \
                   + (int32_t)sc[3] * hsum128_epi32(_mm_madd_epi16(_mm256_extracti128_si256(p2, 1), ones128)) \
                   + (int32_t)sc[4] * hsum128_epi32(_mm_madd_epi16(_mm256_castsi256_si128(p3), ones128)) \
                   + (int32_t)sc[5] * hsum128_epi32(_mm_madd_epi16(_mm256_extracti128_si256(p3, 1), ones128)) \
                   + (int32_t)sc[6] * hsum128_epi32(_mm_madd_epi16(_mm256_castsi256_si128(p4), ones128)) \
                   + (int32_t)sc[7] * hsum128_epi32(_mm_madd_epi16(_mm256_extracti128_si256(p4, 1), ones128)); \
                B += (int32_t)sc[0]*bsp[0] + (int32_t)sc[1]*bsp[1] + (int32_t)sc[2]*bsp[2] + (int32_t)sc[3]*bsp[3] \
                   + (int32_t)sc[4]*bsp[4] + (int32_t)sc[5]*bsp[5] + (int32_t)sc[6]*bsp[6] + (int32_t)sc[7]*bsp[7]; \
            } while (0)
            DO_Q6_TOK(s0, b0, x0);
            DO_Q6_TOK(s1, b1, x1);
            DO_Q6_TOK(s2, b2, x2);
            DO_Q6_TOK(s3, b3, x3);
            #undef DO_Q6_TOK

            ql += 64; qh += 32; sc += 8;
        }
        float dw = bdna_ggml_fp16_to_fp32(w[i].d);
        f0 += x0[i].d * dw * (float)(s0 - 32 * b0);
        f1 += x1[i].d * dw * (float)(s1 - 32 * b1);
        f2 += x2[i].d * dw * (float)(s2 - 32 * b2);
        f3 += x3[i].d * dw * (float)(s3 - 32 * b3);
    }
    out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
}
#endif
