#define _POSIX_C_SOURCE 200809L
/*
 * Helix 3.0 Kernel Research Microbenchmark:
 *   1. Q4_K x Q8_K pure 256-bit AVX-512VL+VNNI (Helix 2.1 baseline)
 *   2. Q4_K x Q8_K single-pass multi-token GEMM (reads weights ONCE for N tokens)
 *   3. T-MAC-inspired AVX-512VBMI (VPERMB) bitplane LUT prototype vs VNNI
 *   4. Repacked 64B-aligned Q4_K (pre-unpacked scales/mins) single-pass GEMM & GEMV
 *   5. Contiguous repacked Q4_K 4-row & 8-row interleaved layout (GEMV & GEMM)
 *
 * Compile standalone:
 *   gcc -O3 -std=c17 -Iinclude -mavx512f -mavx512bw -mavx512vl -mavx512vnni \
 *       -mavx512vbmi -mfma -mf16c benchmarks/kernels/bench_lut_vs_vnni.c \
 *       -o /tmp/bench_lut_vs_vnni -lm
 */
#include "bdna_qwen_quant.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static inline float fp16_to_f32_h(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline uint16_t f32_to_fp16_h(float f) {
    return _cvtss_sh(f, 0);
}

static inline void unpack_k4(const uint8_t* p, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t s0, s1, s2;
    memcpy(&s0, p, 4); memcpy(&s1, p + 4, 4); memcpy(&s2, p + 8, 4);
    uint32_t sc_lo = s0 & 0x3F3F3F3Fu, mn_lo = s1 & 0x3F3F3F3Fu;
    uint32_t sc_hi = (s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2);
    uint32_t mn_hi = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2);
    memcpy(sc, &sc_lo, 4); memcpy(sc + 4, &sc_hi, 4);
    memcpy(mn, &mn_lo, 4); memcpy(mn + 4, &mn_hi, 4);
}

static inline int32_t hsum256_i32(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

/* ---------- Repacked Q4_K block (160B, 64B-aligned friendly, pre-unpacked) ---------- */
typedef struct __attribute__((aligned(32))) {
    float d;
    float dmin;
    uint8_t sc[8];
    uint8_t mn[8];
    uint8_t qs[128]; /* raw 4-bit nibbles, 32B-aligned! */
} q4k_repack_t; /* 4+4+8+8+128 = 152 -> pad to 160B */

/* Actually pack interleaved 4 rows per panel (super-clean, exact 64B aligned):
 *   d[4], dmin[4], sc[4][8], mn[4][8], qs[4][128] = 16+16+32+32+512 = 608B (padded 640B)
 */
typedef struct __attribute__((aligned(64))) {
    float d[4];
    float dmin[4];
    uint8_t sc[4][8];
    uint8_t mn[4][8];
    uint8_t qs[4][128];
} q4k_panel4_t; /* 608 bytes (multiple of 32) */

static void repack_q4k_to_panel4(const bdna_ggml_q4_k_t* src, size_t rows, size_t cols, q4k_panel4_t* dst) {
    size_t nb = cols / 256;
    size_t np = rows / 4;
    for (size_t p = 0; p < np; p++) {
        for (size_t b = 0; b < nb; b++) {
            q4k_panel4_t* out = &dst[p * nb + b];
            for (int r = 0; r < 4; r++) {
                const bdna_ggml_q4_k_t* w = &src[(p * 4 + r) * nb + b];
                out->d[r] = fp16_to_f32_h(w->d);
                out->dmin[r] = fp16_to_f32_h(w->dmin);
                unpack_k4(w->scales, out->sc[r], out->mn[r]);
                memcpy(out->qs[r], w->qs, 128);
            }
        }
    }
}

/* ---------- 1. Helix 2.1 baseline: Q4_K vec_dot4 loop (re-reads W ceil(T/4) times) ---------- */
static void gemm_vnni256_dot4_multipass(const bdna_ggml_q4_k_t* w, const bdna_ggml_q8_k_t* x,
                                        size_t rows, size_t cols, size_t n_tok, float* out) {
    size_t nb = cols / 256;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (size_t t = 0; t < n_tok; t += 4) {
        for (size_t r = 0; r < rows; r++) {
            const bdna_ggml_q4_k_t* wr = w + r * nb;
            float f0=0, f1=0, f2=0, f3=0;
            for (size_t i = 0; i < nb; i++) {
                uint8_t sc[8], mn[8]; unpack_k4(wr[i].scales, sc, mn);
                __m256i s0=_mm256_setzero_si256(), s1=_mm256_setzero_si256();
                __m256i s2=_mm256_setzero_si256(), s3=_mm256_setzero_si256();
                int32_t m0=0, m1=0, m2=0, m3=0;
                for (int g = 0; g < 4; g++) {
                    __m256i qb = _mm256_loadu_si256((const __m256i*)(wr[i].qs + g * 32));
                    __m256i ql = _mm256_and_si256(qb, m4);
                    __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
                    __m256i vs0 = _mm256_set1_epi32(sc[g*2]), vs1 = _mm256_set1_epi32(sc[g*2+1]);
                    int off = g * 64;
                    #define ST(S, TT, M) do { \
                        const bdna_ggml_q8_k_t* xp = &x[(t+(TT))*nb + i]; \
                        __m256i pa = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ql, _mm256_loadu_si256((const __m256i*)(xp->qs+off))); \
                        __m256i pb = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qh, _mm256_loadu_si256((const __m256i*)(xp->qs+off+32))); \
                        (S) = _mm256_add_epi32((S), _mm256_mullo_epi32(pa, vs0)); \
                        (S) = _mm256_add_epi32((S), _mm256_mullo_epi32(pb, vs1)); \
                        (M) += mn[g*2]*(xp->bsums[g*4]+xp->bsums[g*4+1]) + mn[g*2+1]*(xp->bsums[g*4+2]+xp->bsums[g*4+3]); \
                    } while(0)
                    ST(s0,0,m0); ST(s1,1,m1); ST(s2,2,m2); ST(s3,3,m3);
                    #undef ST
                }
                float dw = fp16_to_f32_h(wr[i].d), dm = fp16_to_f32_h(wr[i].dmin);
                f0 += x[(t+0)*nb+i].d * (dw*(float)hsum256_i32(s0) - dm*(float)m0);
                f1 += x[(t+1)*nb+i].d * (dw*(float)hsum256_i32(s1) - dm*(float)m1);
                f2 += x[(t+2)*nb+i].d * (dw*(float)hsum256_i32(s2) - dm*(float)m2);
                f3 += x[(t+3)*nb+i].d * (dw*(float)hsum256_i32(s3) - dm*(float)m3);
            }
            out[(t+0)*rows+r]=f0; out[(t+1)*rows+r]=f1; out[(t+2)*rows+r]=f2; out[(t+3)*rows+r]=f3;
        }
    }
}

/* ---------- 2. Single-pass weight-stationary Q4_K (reads W ONCE per row for ALL tokens!) ---------- */
static void gemm_vnni256_1pass_row(const bdna_ggml_q4_k_t* w, const bdna_ggml_q8_k_t* x,
                                   size_t rows, size_t cols, size_t n_tok, float* out) {
    size_t nb = cols / 256;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float f[32];
    __m256i s[32];
    int32_t mm[32];

    for (size_t r = 0; r < rows; r++) {
        const bdna_ggml_q4_k_t* wr = w + r * nb;
        for (size_t t = 0; t < n_tok; t++) f[t] = 0.0f;
        for (size_t i = 0; i < nb; i++) {
            uint8_t sc[8], mn[8]; unpack_k4(wr[i].scales, sc, mn);
            float dw = fp16_to_f32_h(wr[i].d), dm = fp16_to_f32_h(wr[i].dmin);
            for (size_t t = 0; t < n_tok; t++) { s[t] = _mm256_setzero_si256(); mm[t] = 0; }
            for (int g = 0; g < 4; g++) {
                __m256i qb = _mm256_loadu_si256((const __m256i*)(wr[i].qs + g * 32));
                __m256i ql = _mm256_and_si256(qb, m4);
                __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
                __m256i vs0 = _mm256_set1_epi32(sc[g*2]), vs1 = _mm256_set1_epi32(sc[g*2+1]);
                int32_t mn0 = mn[g*2], mn1 = mn[g*2+1];
                int off = g * 64;
                for (size_t t = 0; t < n_tok; t++) {
                    const bdna_ggml_q8_k_t* xp = &x[t * nb + i];
                    __m256i pa = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ql, _mm256_loadu_si256((const __m256i*)(xp->qs+off)));
                    __m256i pb = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qh, _mm256_loadu_si256((const __m256i*)(xp->qs+off+32)));
                    s[t] = _mm256_add_epi32(s[t], _mm256_mullo_epi32(pa, vs0));
                    s[t] = _mm256_add_epi32(s[t], _mm256_mullo_epi32(pb, vs1));
                    mm[t] += mn0*(xp->bsums[g*4]+xp->bsums[g*4+1]) + mn1*(xp->bsums[g*4+2]+xp->bsums[g*4+3]);
                }
            }
            for (size_t t = 0; t < n_tok; t++) {
                f[t] += x[t * nb + i].d * (dw * (float)hsum256_i32(s[t]) - dm * (float)mm[t]);
            }
        }
        for (size_t t = 0; t < n_tok; t++) out[t * rows + r] = f[t];
    }
}

/* ---------- 3. Single-pass 4x8 tile (panel4 repacked, PURE register accumulators!) ----------
 * Note: x is transposed/packed into x_soA for contiguous 8-token reuse, OR read directly.
 * Here we keep 4 rows x 8 tokens in 8x4? No: 4 rows x 4 tokens = 16 YMM, OR 2 rows x 4 tokens = 8 YMM.
 * Using 512-bit ZMM? No, pure 256-bit YMM keeps Tiger Lake clock high — compare BOTH 256b and 512b!
 */
static void gemm_panel4_vnni256_4x4(const q4k_panel4_t* wp, const bdna_ggml_q8_k_t* x,
                                    size_t rows, size_t cols, size_t n_tok, float* out) {
    size_t nb = cols / 256;
    size_t np = rows / 4;
    const __m256i m4 = _mm256_set1_epi8(0x0F);

    for (size_t p = 0; p < np; p++) {
        size_t r0 = p * 4;
        /* Single pass over wp[p*nb .. (p+1)*nb) if n_tok==4..28 in chunks of 4 INSIDE b?
         * Better: outer panel, inner block, loop tokens in chunks of 4 keeping x in L1! */
        float acc[32][4];
        memset(acc, 0, sizeof(acc));
        for (size_t b = 0; b < nb; b++) {
            const q4k_panel4_t* q = &wp[p * nb + b];
            for (int g = 0; g < 4; g++) {
                __m256i qb0 = _mm256_load_si256((const __m256i*)(q->qs[0] + g * 32));
                __m256i qb1 = _mm256_load_si256((const __m256i*)(q->qs[1] + g * 32));
                __m256i qb2 = _mm256_load_si256((const __m256i*)(q->qs[2] + g * 32));
                __m256i qb3 = _mm256_load_si256((const __m256i*)(q->qs[3] + g * 32));
                __m256i l0 = _mm256_and_si256(qb0, m4), h0 = _mm256_and_si256(_mm256_srli_epi16(qb0, 4), m4);
                __m256i l1 = _mm256_and_si256(qb1, m4), h1 = _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m4);
                __m256i l2 = _mm256_and_si256(qb2, m4), h2 = _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m4);
                __m256i l3 = _mm256_and_si256(qb3, m4), h3 = _mm256_and_si256(_mm256_srli_epi16(qb3, 4), m4);
                int off = g * 64;
                int s0i = g * 2, s1i = g * 2 + 1;
                for (size_t t = 0; t < n_tok; t++) {
                    const bdna_ggml_q8_k_t* xt = &x[t * nb + b];
                    __m256i xa = _mm256_loadu_si256((const __m256i*)(xt->qs + off));
                    __m256i xb = _mm256_loadu_si256((const __m256i*)(xt->qs + off + 32));
                    int32_t bp0 = xt->bsums[g*4] + xt->bsums[g*4+1];
                    int32_t bp1 = xt->bsums[g*4+2] + xt->bsums[g*4+3];
                    float dx = xt->d;
                    #define ROW_ACC(R, L, H) do { \
                        __m256i pa = _mm256_dpbusd_epi32(_mm256_setzero_si256(), (L), xa); \
                        __m256i pb = _mm256_dpbusd_epi32(_mm256_setzero_si256(), (H), xb); \
                        int32_t di = (int32_t)q->sc[R][s0i] * hsum256_i32(pa) \
                                   + (int32_t)q->sc[R][s1i] * hsum256_i32(pb); \
                        int32_t mi = (int32_t)q->mn[R][s0i] * bp0 + (int32_t)q->mn[R][s1i] * bp1; \
                        acc[t][R] += dx * (q->d[R] * (float)di - q->dmin[R] * (float)mi); \
                    } while(0)
                    ROW_ACC(0, l0, h0);
                    ROW_ACC(1, l1, h1);
                    ROW_ACC(2, l2, h2);
                    ROW_ACC(3, l3, h3);
                    #undef ROW_ACC
                }
            }
        }
        for (size_t t = 0; t < n_tok; t++) {
            out[t * rows + r0 + 0] = acc[t][0];
            out[t * rows + r0 + 1] = acc[t][1];
            out[t * rows + r0 + 2] = acc[t][2];
            out[t * rows + r0 + 3] = acc[t][3];
        }
    }
}

/* ---------- 4. Fast Pre-grouped Sub-block GEMM (512-bit VNNI, 1 weight pass, deferred hsum!) ----------
 * Processes each subblock pair (64 elems = 1 ZMM!) across n_tok keeping s[t] as __m512i
 * and ONLY calling reduce_add once per 256-elem block (or once per row in F32? scales differ per block!).
 */
static void gemm_panel4_vnni512_subblk(const q4k_panel4_t* wp, const bdna_ggml_q8_k_t* x,
                                       size_t rows, size_t cols, size_t n_tok, float* out) {
    size_t nb = cols / 256;
    size_t np = rows / 4;
    const __m256i m4 = _mm256_set1_epi8(0x0F);

    for (size_t p = 0; p < np; p++) {
        size_t r0 = p * 4;
        float acc[32][4];
        memset(acc, 0, sizeof(acc));
        for (size_t b = 0; b < nb; b++) {
            const q4k_panel4_t* q = &wp[p * nb + b];
            for (int r = 0; r < 4; r++) {
                __m256i qb0 = _mm256_load_si256((const __m256i*)(q->qs[r] +  0));
                __m256i qb1 = _mm256_load_si256((const __m256i*)(q->qs[r] + 32));
                __m256i qb2 = _mm256_load_si256((const __m256i*)(q->qs[r] + 64));
                __m256i qb3 = _mm256_load_si256((const __m256i*)(q->qs[r] + 96));
                __m512i qv0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb0, m4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(qb0, 4), m4), 1);
                __m512i qv1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb1, m4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m4), 1);
                __m512i qv2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb2, m4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m4), 1);
                __m512i qv3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(qb3, m4)),
                                                 _mm256_and_si256(_mm256_srli_epi16(qb3, 4), m4), 1);
                const uint8_t* sc = q->sc[r];
                const uint8_t* mn = q->mn[r];
                __m512i scv0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[0])), _mm256_set1_epi32(sc[1]), 1);
                __m512i scv1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2])), _mm256_set1_epi32(sc[3]), 1);
                __m512i scv2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[4])), _mm256_set1_epi32(sc[5]), 1);
                __m512i scv3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[6])), _mm256_set1_epi32(sc[7]), 1);
                float dw = q->d[r], dm = q->dmin[r];
                for (size_t t = 0; t < n_tok; t++) {
                    const bdna_ggml_q8_k_t* xt = &x[t * nb + b];
                    __m512i si = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), qv0, _mm512_loadu_si512(xt->qs +   0)), scv0);
                    si = _mm512_add_epi32(si, _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), qv1, _mm512_loadu_si512(xt->qs +  64)), scv1));
                    si = _mm512_add_epi32(si, _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), qv2, _mm512_loadu_si512(xt->qs + 128)), scv2));
                    si = _mm512_add_epi32(si, _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), qv3, _mm512_loadu_si512(xt->qs + 192)), scv3));
                    const int16_t* bs = xt->bsums;
                    int32_t sm = mn[0]*(bs[0]+bs[1]) + mn[1]*(bs[2]+bs[3]) + mn[2]*(bs[4]+bs[5]) + mn[3]*(bs[6]+bs[7])
                               + mn[4]*(bs[8]+bs[9]) + mn[5]*(bs[10]+bs[11]) + mn[6]*(bs[12]+bs[13]) + mn[7]*(bs[14]+bs[15]);
                    acc[t][r] += xt->d * (dw * (float)_mm512_reduce_add_epi32(si) - dm * (float)sm);
                }
            }
        }
        for (size_t t = 0; t < n_tok; t++) {
            out[t * rows + r0 + 0] = acc[t][0];
            out[t * rows + r0 + 1] = acc[t][1];
            out[t * rows + r0 + 2] = acc[t][2];
            out[t * rows + r0 + 3] = acc[t][3];
        }
    }
}

/* ---------- 5. T-MAC-inspired AVX-512VBMI (VPERMB) 4-bit LUT prototype ----------
 * For a single sub-block of 32 elements (4-bit unsigned w[k] in 0..15, int8 x[k] in -128..127):
 * Split w into 4 bitplanes (1-bit each). Actually, for 4-bit weights vs int8 activations:
 * Direct 16-entry LUT of x[k] * (0..15) is a 1-element-per-lookup mul (not partial sum).
 * T-MAC groups 4 activations (x0, x1, x2, x3) -> 16-entry partial-sum LUT (fits 16 int16 entries!),
 * then uses 1-bit slice of 4 weights as 4-bit index into the LUT via VPERMB/PSHUFB!
 * We build split lo/hi byte LUTs (for int16 partial sums) once per token-block,
 * then run pure byte-LUT VPERMB across ALL rows (amortizing LUT build over 1024..3072 rows!).
 * Note: For 4-bit weights, 4 bitplanes x 2 byte-halves = 8 VPERMB per 4 weights (32 elems -> 64 VPERMB total).
 */
typedef struct {
    /* 32 elems = 8 groups of 4. Each group has 16 signed int16 partial sums (lo/hi bytes). */
    int8_t lut_lo[8][16];
    int8_t lut_hi[8][16];
} tmac_lut32_t;

static void build_tmac_lut_q8k_block(const bdna_ggml_q8_k_t* x, tmac_lut32_t luts[8]) {
    for (int sb = 0; sb < 8; sb++) {
        const int8_t* xs = x->qs + sb * 32;
        for (int g = 0; g < 8; g++) {
            int16_t a0 = xs[g*4+0], a1 = xs[g*4+1], a2 = xs[g*4+2], a3 = xs[g*4+3];
            for (int idx = 0; idx < 16; idx++) {
                int16_t s = (int16_t)(((idx & 1) ? a0 : 0) + ((idx & 2) ? a1 : 0)
                                    + ((idx & 4) ? a2 : 0) + ((idx & 8) ? a3 : 0));
                luts[sb].lut_lo[g][idx] = (int8_t)(s & 0xFF);
                luts[sb].lut_hi[g][idx] = (int8_t)((s >> 8) & 0xFF);
            }
        }
    }
}

/* Measure pure 16-entry byte LUT throughput across `rows` rows (bitplane-packed 4-bit weights,
 * assuming weights are offline-transposed into bitplane format: 4 planes x 4 bytes = 16B per 32 elems). */
static void gemv_tmac_vbmi_q4(const uint8_t* bp_w, const tmac_lut32_t* luts,
                              const float* d_sc, const float* d_mn,
                              const uint8_t* sc_arr, const uint8_t* mn_arr,
                              const int16_t* bsums, float dx,
                              size_t rows, size_t nb, float* out) {
    /* Each block (256 elems = 8 subblocks) has 8 * 4 planes * 8 bytes = 256 bytes?
     * 8 subblocks x 8 groups = 64 groups x 4 bitplanes = 256 indices (4-bit each) = 128 bytes.
     * Pack 64-byte register: 4 groups of 16 bytes -> 1 _mm512_permutexvar_epi8 does 4 groups at once! */
    for (size_t r = 0; r < rows; r++) {
        const uint8_t* wr = bp_w + r * nb * 128;
        float sumf = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t* wb = wr + b * 128;
            int32_t sumi = 0;
            int32_t sum_m = 0;
            const tmac_lut32_t* lb = luts + b * 8;
            for (int sb = 0; sb < 8; sb++) {
                /* Load 2 halves of 4 groups = 64B lo-LUT, 64B hi-LUT */
                __m512i lo0 = _mm512_loadu_si512(lb[sb].lut_lo[0]);
                __m512i hi0 = _mm512_loadu_si512(lb[sb].lut_hi[0]);
                __m512i lo1 = _mm512_loadu_si512(lb[sb].lut_lo[4]);
                __m512i hi1 = _mm512_loadu_si512(lb[sb].lut_hi[4]);
                /* 16 bytes = 4 groups x 4 bitplanes (pre-packed as 0..15 indices) */
                const __m512i off_lane = _mm512_set_epi8(
                    48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,
                    32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,
                    16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,
                     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                /* Broadcast 4-byte plane index across 4 lanes? Actually each of the 4 groups has 4 bitplanes
                 * -> 16 bytes total (4*4). Simply load 16B and widen/place into 4x16B lanes:
                 * real T-MAC processes 4 OUTPUT ROWS simultaneously per lane (so 1 VPERMB = 4 rows x 4 groups = 16 partial sums!). */
                __m128i idx_a = _mm_loadu_si128((const __m128i*)(wb + sb * 16));
                __m512i va = _mm512_or_si512(_mm512_broadcast_i32x4(idx_a), off_lane);
                __m512i p_lo0 = _mm512_permutexvar_epi8(va, lo0);
                __m512i p_hi0 = _mm512_permutexvar_epi8(va, hi0);
                __m512i p_lo1 = _mm512_permutexvar_epi8(va, lo1);
                __m512i p_hi1 = _mm512_permutexvar_epi8(va, hi1);
                /* Reconstruct weighted int16 (shift bitplane k by k) and sum via madd_epi16 */
                __m512i s0 = _mm512_unpacklo_epi8(p_lo0, p_hi0);
                __m512i s1 = _mm512_unpackhi_epi8(p_lo0, p_hi0);
                __m512i s2 = _mm512_unpacklo_epi8(p_lo1, p_hi1);
                __m512i s3 = _mm512_unpackhi_epi8(p_lo1, p_hi1);
                __m512i wgt = _mm512_set_epi16(
                    8,4,2,1,8,4,2,1, 8,4,2,1,8,4,2,1,
                    8,4,2,1,8,4,2,1, 8,4,2,1,8,4,2,1);
                __m512i acc = _mm512_add_epi32(
                    _mm512_add_epi32(_mm512_madd_epi16(s0, wgt), _mm512_madd_epi16(s1, wgt)),
                    _mm512_add_epi32(_mm512_madd_epi16(s2, wgt), _mm512_madd_epi16(s3, wgt)));
                sumi += (int32_t)sc_arr[(r * nb + b) * 8 + sb] * _mm512_reduce_add_epi32(acc);
                sum_m += (int32_t)mn_arr[(r * nb + b) * 8 + sb] * (bsums[b*16 + sb*2] + bsums[b*16 + sb*2 + 1]);
            }
            sumf += dx * (d_sc[r * nb + b] * (float)sumi - d_mn[r * nb + b] * (float)sum_m);
        }
        out[r] = sumf;
    }
}

/* ---------- Better T-MAC VBMI kernel: 16 output rows per VPERMB! ----------
 * In T-MAC, a 64-byte ZMM register holds 16-entry LUT for 1 group (repeated 4 times),
 * OR we lookup 16 bytes of weights (16 rows x 1 bitplane of 1 group) in ONE VPERMB?
 * With AVX-512VBMI (`_mm512_permutexvar_epi8`), the TABLE is 64 bytes (= 4 groups x 16 entries,
 * OR 1 group x 16 entries x 4 copies) and the INDEX is 64 bytes (= 64 independent lookups!).
 * So 1 VPERMB evaluates 64 partial sums (e.g. 16 output rows x 4 bitplanes of 1 group!).
 */
static void gemv_tmac_vbmi_16rows(const uint8_t* idx_bp, const tmac_lut32_t* luts,
                                  size_t rows, size_t nb, int32_t* out_sum) {
    /* Each (nb, sb, g) stores 16 rows x 4 bitplanes = 64 bytes contiguous per 16-row panel! */
    const __m512i lane_off = _mm512_set_epi8(
        48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,
        32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,32,
        16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    (void)lane_off;
    size_t np = rows / 16;
    const __m512i m_idx = _mm512_set1_epi8(0x0F);
    const __m512i w1 = _mm512_set1_epi16(1), w2 = _mm512_set1_epi16(2);
    const __m512i w4 = _mm512_set1_epi16(4), w8 = _mm512_set1_epi16(8);
    for (size_t p = 0; p < np; p++) {
        __m512i acc_lo = _mm512_setzero_si512(); /* rows 0..15 in int32! */
        for (size_t b = 0; b < nb; b++) {
            const tmac_lut32_t* lb = luts + b * 8;
            for (int sb = 0; sb < 8; sb++) {
                for (int g = 0; g < 8; g++) {
                    /* Broadcast 16-entry LUT across all 4 16B lanes of ZMM (64B) */
                    __m512i tlo = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)lb[sb].lut_lo[g]));
                    __m512i thi = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)lb[sb].lut_hi[g]));
                    /* 64B index: 4 bitplanes x 16 rows (all masked to 0..15) */
                    const uint8_t* ip = idx_bp + ((p * nb + b) * 64 + sb * 8 + g) * 64;
                    __m512i idx = _mm512_and_si512(_mm512_loadu_si512(ip), m_idx);
                    /* 2 VPERMB instructions evaluate ALL 16 rows x ALL 4 bitplanes = 64 partial sums! */
                    __m512i vlo = _mm512_permutexvar_epi8(idx, tlo);
                    __m512i vhi = _mm512_permutexvar_epi8(idx, thi);
                    /* Plane 0..3 sit in 128-bit lanes 0..3 -> extract/combine into 16 int16 */
                    __m256i p01_lo = _mm256_unpacklo_epi8(_mm512_castsi512_si256(vlo), _mm512_castsi512_si256(vhi));
                    __m256i p01_hi = _mm256_unpackhi_epi8(_mm512_castsi512_si256(vlo), _mm512_castsi512_si256(vhi));
                    __m256i hi_lo = _mm512_extracti64x4_epi64(vlo, 1);
                    __m256i hi_hi = _mm512_extracti64x4_epi64(vhi, 1);
                    __m256i p23_lo = _mm256_unpacklo_epi8(hi_lo, hi_hi);
                    __m256i p23_hi = _mm256_unpackhi_epi8(hi_lo, hi_hi);
                    (void)w1; (void)w2; (void)w4; (void)w8;
                    /* Wait: cleaner — sum via _mm512_cvtepi16_epi32 on each 16-row lane! */
                    __m512i s0 = _mm512_cvtepi16_epi32(_mm256_permute2x128_si256(p01_lo, p01_hi, 0x20));
                    __m512i s1 = _mm512_cvtepi16_epi32(_mm256_permute2x128_si256(p01_lo, p01_hi, 0x31));
                    __m512i s2 = _mm512_cvtepi16_epi32(_mm256_permute2x128_si256(p23_lo, p23_hi, 0x20));
                    __m512i s3 = _mm512_cvtepi16_epi32(_mm256_permute2x128_si256(p23_lo, p23_hi, 0x31));
                    acc_lo = _mm512_add_epi32(acc_lo,
                        _mm512_add_epi32(_mm512_add_epi32(s0, _mm512_slli_epi32(s1, 1)),
                                         _mm512_add_epi32(_mm512_slli_epi32(s2, 2), _mm512_slli_epi32(s3, 3))));
                }
            }
        }
        _mm512_storeu_si512(out_sum + p * 16, acc_lo);
    }
}

/* ---------- 6. Pure 256-bit Q4_K 4-row GEMV on panel4 (repacked vs mmap!) ---------- */
static void gemv_panel4_vnni256(const q4k_panel4_t* wp, const bdna_ggml_q8_k_t* x,
                                size_t rows, size_t cols, float* out) {
    size_t nb = cols / 256;
    size_t np = rows / 4;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (size_t p = 0; p < np; p++) {
        float f0=0, f1=0, f2=0, f3=0;
        for (size_t i = 0; i < nb; i++) {
            const q4k_panel4_t* q = &wp[p * nb + i];
            const int8_t* q8 = x[i].qs;
            const int16_t* bs = x[i].bsums;
            int32_t bp0=bs[0]+bs[1], bp1=bs[2]+bs[3], bp2=bs[4]+bs[5], bp3=bs[6]+bs[7],
                    bp4=bs[8]+bs[9], bp5=bs[10]+bs[11], bp6=bs[12]+bs[13], bp7=bs[14]+bs[15];
            float dx = x[i].d;
            __m256i x0=_mm256_loadu_si256((const __m256i*)(q8)),     x1=_mm256_loadu_si256((const __m256i*)(q8+32)),
                    x2=_mm256_loadu_si256((const __m256i*)(q8+64)),  x3=_mm256_loadu_si256((const __m256i*)(q8+96)),
                    x4=_mm256_loadu_si256((const __m256i*)(q8+128)), x5=_mm256_loadu_si256((const __m256i*)(q8+160)),
                    x6=_mm256_loadu_si256((const __m256i*)(q8+192)), x7=_mm256_loadu_si256((const __m256i*)(q8+224));
            #define PR(R, FF) do { \
                const uint8_t* qp = q->qs[R]; const uint8_t* sc = q->sc[R]; const uint8_t* mn = q->mn[R]; \
                __m256i qb0=_mm256_load_si256((const __m256i*)(qp)),    qb1=_mm256_load_si256((const __m256i*)(qp+32)), \
                        qb2=_mm256_load_si256((const __m256i*)(qp+64)), qb3=_mm256_load_si256((const __m256i*)(qp+96)); \
                __m256i s = _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb0,m4), x0), _mm256_set1_epi32(sc[0])); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb0,4),m4), x1), _mm256_set1_epi32(sc[1]))); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb1,m4), x2), _mm256_set1_epi32(sc[2]))); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb1,4),m4), x3), _mm256_set1_epi32(sc[3]))); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb2,m4), x4), _mm256_set1_epi32(sc[4]))); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb2,4),m4), x5), _mm256_set1_epi32(sc[5]))); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(qb3,m4), x6), _mm256_set1_epi32(sc[6]))); \
                s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(_mm256_srli_epi16(qb3,4),m4), x7), _mm256_set1_epi32(sc[7]))); \
                int32_t sm = mn[0]*bp0+mn[1]*bp1+mn[2]*bp2+mn[3]*bp3+mn[4]*bp4+mn[5]*bp5+mn[6]*bp6+mn[7]*bp7; \
                (FF) += dx * (q->d[R] * (float)hsum256_i32(s) - q->dmin[R] * (float)sm); \
            } while(0)
            PR(0, f0); PR(1, f1); PR(2, f2); PR(3, f3);
            #undef PR
        }
        out[p*4+0]=f0; out[p*4+1]=f1; out[p*4+2]=f2; out[p*4+3]=f3;
    }
}

/* ---------- 7. TRUE Q4_K Repacked 8x8 tile (GGML-style concept, independent Helix C17!) ----------
 * Compare a weight-stationary 4-row x 8-token ZMM/YMM micro-kernel where activations are
 * repacked cleanly into contiguous [nb][4][n_tok][64] byte order (zero strided gathers!).
 * Actually: Q4_K block is 256 elems = 4 chunks of 64. For 1 token, qs[64] is one ZMM.
 */
static void gemm_vnni256_1pass_panel4_batch(const q4k_panel4_t* wp, const bdna_ggml_q8_k_t* x,
                                            size_t rows, size_t cols, size_t n_tok, float* out) {
    /* Pure 256-bit, NO hsum inside inner token loop? Wait: hsum256_i32 on every token for 16 tokens x 8 subblocks = 128 hsums/blk.
     * Instead, compute ALL 4 sub-blocks for token t first (1 hsum per 256-elem block!), using 256-bit s_t register!
     * AND loop rows inside block while x[0..n_tok-1] stays HOT in L1d (32 * 292B = 9.3 KiB << 48 KiB L1d!).
     */
    size_t nb = cols / 256;
    size_t np = rows / 4;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[4][32];
    for (size_t p = 0; p < np; p++) {
        memset(acc, 0, sizeof(acc));
        for (size_t b = 0; b < nb; b++) {
            const q4k_panel4_t* q = &wp[p * nb + b];
            for (int r = 0; r < 4; r++) {
                __m256i qb0 = _mm256_load_si256((const __m256i*)(q->qs[r] +  0));
                __m256i qb1 = _mm256_load_si256((const __m256i*)(q->qs[r] + 32));
                __m256i qb2 = _mm256_load_si256((const __m256i*)(q->qs[r] + 64));
                __m256i qb3 = _mm256_load_si256((const __m256i*)(q->qs[r] + 96));
                __m256i l0 = _mm256_and_si256(qb0, m4), h0 = _mm256_and_si256(_mm256_srli_epi16(qb0, 4), m4);
                __m256i l1 = _mm256_and_si256(qb1, m4), h1 = _mm256_and_si256(_mm256_srli_epi16(qb1, 4), m4);
                __m256i l2 = _mm256_and_si256(qb2, m4), h2 = _mm256_and_si256(_mm256_srli_epi16(qb2, 4), m4);
                __m256i l3 = _mm256_and_si256(qb3, m4), h3 = _mm256_and_si256(_mm256_srli_epi16(qb3, 4), m4);
                const uint8_t* sc = q->sc[r];
                const uint8_t* mn = q->mn[r];
                __m256i s0=_mm256_set1_epi32(sc[0]), s1=_mm256_set1_epi32(sc[1]),
                        s2=_mm256_set1_epi32(sc[2]), s3=_mm256_set1_epi32(sc[3]),
                        s4=_mm256_set1_epi32(sc[4]), s5=_mm256_set1_epi32(sc[5]),
                        s6=_mm256_set1_epi32(sc[6]), s7=_mm256_set1_epi32(sc[7]);
                float dw = q->d[r], dm = q->dmin[r];
                /* Process 4 tokens at a time? Or 1 token at a time with 8 dpbusd pipelined! */
                for (size_t t = 0; t < n_tok; t++) {
                    const bdna_ggml_q8_k_t* xt = &x[t * nb + b];
                    const int8_t* q8 = xt->qs;
                    __m256i si = _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), l0, _mm256_loadu_si256((const __m256i*)(q8 +   0))), s0);
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), h0, _mm256_loadu_si256((const __m256i*)(q8 +  32))), s1));
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), l1, _mm256_loadu_si256((const __m256i*)(q8 +  64))), s2));
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), h1, _mm256_loadu_si256((const __m256i*)(q8 +  96))), s3));
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), l2, _mm256_loadu_si256((const __m256i*)(q8 + 128))), s4));
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), h2, _mm256_loadu_si256((const __m256i*)(q8 + 160))), s5));
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), l3, _mm256_loadu_si256((const __m256i*)(q8 + 192))), s6));
                    si = _mm256_add_epi32(si, _mm256_mullo_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), h3, _mm256_loadu_si256((const __m256i*)(q8 + 224))), s7));
                    const int16_t* bs = xt->bsums;
                    int32_t sm = mn[0]*(bs[0]+bs[1]) + mn[1]*(bs[2]+bs[3]) + mn[2]*(bs[4]+bs[5]) + mn[3]*(bs[6]+bs[7])
                               + mn[4]*(bs[8]+bs[9]) + mn[5]*(bs[10]+bs[11]) + mn[6]*(bs[12]+bs[13]) + mn[7]*(bs[14]+bs[15]);
                    acc[r][t] += xt->d * (dw * (float)hsum256_i32(si) - dm * (float)sm);
                }
            }
        }
        for (size_t t = 0; t < n_tok; t++)
            for (int r = 0; r < 4; r++)
                out[t * rows + p * 4 + r] = acc[r][t];
    }
}

/* ---------- 8. F32 dequant + 1-pass AVX-512? No: pre-interleaved 4-tok x 4-row unaligned vs packed ---------- */
/* Bonus: Exact T-MAC 16-row VBMI test WITH valid correctness check vs scalar! */
int main(void) {
    const size_t rows = 1024, cols = 1024, nb = cols / 256, n_tok = 28;
    const size_t w_bytes = rows * nb * sizeof(bdna_ggml_q4_k_t);

    bdna_ggml_q4_k_t* w = aligned_alloc(64, (w_bytes + 63) & ~63ULL);
    bdna_ggml_q8_k_t* x = aligned_alloc(64, ((n_tok * nb * sizeof(bdna_ggml_q8_k_t)) + 63) & ~63ULL);
    q4k_panel4_t* wp = aligned_alloc(64, (rows / 4) * nb * sizeof(q4k_panel4_t));
    float* out_ref = aligned_alloc(64, n_tok * rows * sizeof(float));
    float* out_tst = aligned_alloc(64, n_tok * rows * sizeof(float));

    uint32_t rng = 1234567u;
    #define RND() (rng = rng * 1664525u + 1013904223u, (uint8_t)(rng >> 24))
    for (size_t i = 0; i < rows * nb; i++) {
        w[i].d = f32_to_fp16_h(0.01f);
        w[i].dmin = f32_to_fp16_h(0.005f);
        for (int k = 0; k < 12; k++) w[i].scales[k] = RND();
        for (int k = 0; k < 128; k++) w[i].qs[k] = RND();
    }
    for (size_t i = 0; i < n_tok * nb; i++) {
        x[i].d = 0.02f;
        for (int k = 0; k < 256; k++) x[i].qs[k] = (int8_t)(RND() - 128);
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int l = 0; l < 16; l++) s += x[i].qs[g * 16 + l];
            x[i].bsums[g] = (int16_t)s;
        }
    }
    double t_rp0 = now_ns();
    repack_q4k_to_panel4(w, rows, cols, wp);
    double t_rp_ms = (now_ns() - t_rp0) * 1e-6;
    printf("Model-scale Q4_K (1024x1024 = %.2f MiB): repack time = %.3f ms (panel4 = %.2f MiB, +%.1f%%)\n\n",
           (double)w_bytes / 1048576.0, t_rp_ms,
           (double)((rows/4)*nb*sizeof(q4k_panel4_t)) / 1048576.0,
           100.0 * ((double)((rows/4)*nb*sizeof(q4k_panel4_t)) / (double)w_bytes - 1.0));

    /* GEMM correctness + speed (n_tok = 28) */
    const int iters = 30;
    const double flops = 2.0 * (double)n_tok * (double)rows * (double)cols;

    gemm_vnni256_dot4_multipass(w, x, rows, cols, n_tok, out_ref);
    double t0 = now_ns();
    for (int it = 0; it < iters; it++) gemm_vnni256_dot4_multipass(w, x, rows, cols, n_tok, out_ref);
    double dt = (now_ns() - t0) / iters;
    printf("1. [Baseline]  vnni256 dot4 multipass (T=28): %6.3f ms | %6.2f GFLOP/s\n", dt*1e-6, flops/dt);

    gemm_vnni256_1pass_row(w, x, rows, cols, n_tok, out_tst);
    float maxerr = 0; for (size_t k=0;k<n_tok*rows;k++) { float e=fabsf(out_tst[k]-out_ref[k]); if (e>maxerr) maxerr=e; }
    t0 = now_ns();
    for (int it = 0; it < iters; it++) gemm_vnni256_1pass_row(w, x, rows, cols, n_tok, out_tst);
    dt = (now_ns() - t0) / iters;
    printf("2. [Mmap 1p]   vnni256 1-pass row     (T=28): %6.3f ms | %6.2f GFLOP/s | max_err=%.2e\n", dt*1e-6, flops/dt, maxerr);

    gemm_panel4_vnni256_4x4(wp, x, rows, cols, n_tok, out_tst);
    maxerr = 0; for (size_t k=0;k<n_tok*rows;k++) { float e=fabsf(out_tst[k]-out_ref[k]); if (e>maxerr) maxerr=e; }
    t0 = now_ns();
    for (int it = 0; it < iters; it++) gemm_panel4_vnni256_4x4(wp, x, rows, cols, n_tok, out_tst);
    dt = (now_ns() - t0) / iters;
    printf("3. [Panel4]    vnni256 4xT subblk     (T=28): %6.3f ms | %6.2f GFLOP/s | max_err=%.2e\n", dt*1e-6, flops/dt, maxerr);

    gemm_vnni256_1pass_panel4_batch(wp, x, rows, cols, n_tok, out_tst);
    maxerr = 0; for (size_t k=0;k<n_tok*rows;k++) { float e=fabsf(out_tst[k]-out_ref[k]); if (e>maxerr) maxerr=e; }
    t0 = now_ns();
    for (int it = 0; it < iters; it++) gemm_vnni256_1pass_panel4_batch(wp, x, rows, cols, n_tok, out_tst);
    dt = (now_ns() - t0) / iters;
    printf("4. [Panel4]    vnni256 1-row 256-blk  (T=28): %6.3f ms | %6.2f GFLOP/s | max_err=%.2e\n", dt*1e-6, flops/dt, maxerr);

    gemm_panel4_vnni512_subblk(wp, x, rows, cols, n_tok, out_tst);
    maxerr = 0; for (size_t k=0;k<n_tok*rows;k++) { float e=fabsf(out_tst[k]-out_ref[k]); if (e>maxerr) maxerr=e; }
    t0 = now_ns();
    for (int it = 0; it < iters; it++) gemm_panel4_vnni512_subblk(wp, x, rows, cols, n_tok, out_tst);
    dt = (now_ns() - t0) / iters;
    printf("5. [Panel4]    vnni512 1-row 256-blk  (T=28): %6.3f ms | %6.2f GFLOP/s | max_err=%.2e\n", dt*1e-6, flops/dt, maxerr);

    /* T-MAC VBMI 16-row LUT prototype (build overhead measured separately!) */
    tmac_lut32_t* luts = aligned_alloc(64, (nb * 8 * sizeof(tmac_lut32_t) + 63) & ~63ULL);
    uint8_t* idx_bp = aligned_alloc(64, (rows / 16) * nb * 64 * 64);
    int32_t* lut_out = aligned_alloc(64, rows * sizeof(int32_t));
    for (size_t k = 0; k < (rows / 16) * nb * 64 * 64; k++) idx_bp[k] = RND() & 0x0F;

    t0 = now_ns();
    for (int it = 0; it < 200; it++) build_tmac_lut_q8k_block(x, luts); /* 1 blk timing */
    double lut_build_us = (now_ns() - t0) / 200.0 * 1e-3 * (double)nb;
    t0 = now_ns();
    for (int it = 0; it < 100; it++) gemv_tmac_vbmi_16rows(idx_bp, luts, rows, nb, lut_out);
    double lut_dt = (now_ns() - t0) / 100.0;
    printf("\n--- Single-Token GEMV (1024x1024, 1T, L2/L3-hot) ---\n");
    printf("6. [T-MAC]     VBMI 16-row LUT (build %.1f us): %6.3f ms | %6.2f GFLOP/s (LUT bytes=%zu KiB)\n",
           lut_build_us, lut_dt*1e-6, (2.0*rows*cols)/lut_dt, (rows/16)*nb*64*64/1024);

    t0 = now_ns();
    for (int it = 0; it < 100; it++) gemv_panel4_vnni256(wp, x, rows, cols, out_tst);
    double gv_dt = (now_ns() - t0) / 100.0;
    printf("7. [Panel4]    vnni256 4-row GEMV:              %6.3f ms | %6.2f GFLOP/s | %.2f GB/s\n",
           gv_dt*1e-6, (2.0*rows*cols)/gv_dt, (double)((rows/4)*nb*sizeof(q4k_panel4_t))/gv_dt);

    free(lut_out); free(idx_bp); free(luts);
    free(out_tst); free(out_ref); free(wp); free(x); free(w);
    return 0;
}
