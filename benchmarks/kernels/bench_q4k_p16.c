#define _POSIX_C_SOURCE 200809L
/*
 * Helix 3.0 Breakthrough Microbenchmark:
 *   Broadcast-VPDPBUSD Weight-Stationary Interleaved Q4_K (16 rows x T tokens, ZERO hsum!)
 *
 *   Layout for panel of 16 rows, per 256-elem superblock b, per 32-elem subblock s (0..7),
 *   per 4-elem k-group kg (0..7):
 *     qs[kg][row=0..15][0..3]  -> 64 bytes = 1 cacheline = 1 ZMM!
 *     sc[s][row=0..15]         -> 16 bytes (uint8)
 *     mn[s][row=0..15]         -> 16 bytes (uint8)
 *   Plus per-row d[16], dmin[16] (float, 64B each).
 *
 *   Total per 16 rows x 256 elems:
 *     64*64 + 8*16 + 8*16 + 64 + 64 = 4096 + 256 + 128 = 4480? WAIT:
 *     8 subblocks * 8 kg * 64B = 4096B -> that's 8-bit unpacked!
 *     Keep 4-bit nibbles packed (2 subblocks / 1 byte = lo/hi nibble!):
 *     4 pairs * 8 kg * 64B = 2048B = 128B/row (EXACT SAME SIZE AS Q4_K qs[128]!!).
 *     Total = 2048 + 128(sc) + 128(mn) + 64(d) + 64(dmin) = 2432 B vs 2304 B raw (+5.5% ONLY!!).
 *
 *   Inner loop for 1 subblock-pair (64 elems = 2 subblocks):
 *     for kg = 0..7:
 *       __m512i wpack = load(qs[pair][kg]);         // 1 load -> 16 rows x 8 weights (lo & hi nibble!)
 *       __m512i wl = and(wpack, 0x0F);              // 16 rows x 4 uint8 (subblock 2*pair)
 *       __m512i wh = and(srli_epi16(wpack,4),0x0F); // 16 rows x 4 uint8 (subblock 2*pair+1)
 *       for t = 0..T-1:
 *         acc_lo[t] = dpbusd(acc_lo[t], wl, bcast_i32(x[t], off_lo + kg*4));
 *         acc_hi[t] = dpbusd(acc_hi[t], wh, bcast_i32(x[t], off_hi + kg*4));
 *     // AFTER 8 kg steps: ZERO hsum! Apply sc_lo, sc_hi, mn_lo, mn_hi directly across 16 rows!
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

static inline void unpack_k4(const uint8_t* p, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t s0, s1, s2;
    memcpy(&s0, p, 4); memcpy(&s1, p + 4, 4); memcpy(&s2, p + 8, 4);
    uint32_t sc_lo = s0 & 0x3F3F3F3Fu, mn_lo = s1 & 0x3F3F3F3Fu;
    uint32_t sc_hi = (s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2);
    uint32_t mn_hi = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2);
    memcpy(sc, &sc_lo, 4); memcpy(sc + 4, &sc_hi, 4);
    memcpy(mn, &mn_lo, 4); memcpy(mn + 4, &mn_hi, 4);
}

/* 16 rows x 256 elems = 2432 bytes (+5.5% over raw 2304B Q4_K!) */
typedef struct __attribute__((aligned(64))) {
    float d[16];
    float dmin[16];
    uint8_t sc[8][16];
    uint8_t mn[8][16];
    uint8_t qs[4][8][64]; /* [pair 0..3][kg 0..7][row 0..15][byte 0..3] */
} q4k_p16_t;

static void repack_q4k_p16(const bdna_ggml_q4_k_t* src, size_t rows, size_t cols, q4k_p16_t* dst) {
    size_t nb = cols / 256;
    size_t np = rows / 16;
    for (size_t p = 0; p < np; p++) {
        for (size_t b = 0; b < nb; b++) {
            q4k_p16_t* o = &dst[p * nb + b];
            for (int r = 0; r < 16; r++) {
                const bdna_ggml_q4_k_t* w = &src[(p * 16 + r) * nb + b];
                o->d[r] = _cvtsh_ss(w->d);
                o->dmin[r] = _cvtsh_ss(w->dmin);
                uint8_t sc[8], mn[8];
                unpack_k4(w->scales, sc, mn);
                for (int s = 0; s < 8; s++) { o->sc[s][r] = sc[s]; o->mn[s][r] = mn[s]; }
                for (int pair = 0; pair < 4; pair++) {
                    for (int kg = 0; kg < 8; kg++) {
                        memcpy(&o->qs[pair][kg][r * 4], &w->qs[pair * 32 + kg * 4], 4);
                    }
                }
            }
        }
    }
}

/* Pre-transpose Q8_K activations for panel kernel: [nb][8][n_tok] uint32_t? No, just read directly with set1_epi32! */
static void gemm_p16_vnni512_tile(const q4k_p16_t* wp, const bdna_ggml_q8_k_t* x,
                                  size_t rows, size_t cols, size_t n_tok,
                                  int tile_t, float* out) {
    size_t nb = cols / 256;
    size_t np = rows / 16;
    const __m512i m4 = _mm512_set1_epi8(0x0F);

    for (size_t p = 0; p < np; p++) {
        size_t r0 = p * 16;
        if (tile_t == 8) {
            size_t t = 0;
            for (; t + 8 <= n_tok; t += 8) {
                __m512 f0=_mm512_setzero_ps(), f1=_mm512_setzero_ps(), f2=_mm512_setzero_ps(), f3=_mm512_setzero_ps();
                __m512 f4=_mm512_setzero_ps(), f5=_mm512_setzero_ps(), f6=_mm512_setzero_ps(), f7=_mm512_setzero_ps();
                for (size_t b = 0; b < nb; b++) {
                    const q4k_p16_t* q = &wp[p * nb + b];
                    __m512 d_vec = _mm512_load_ps(q->d);
                    __m512 dm_vec = _mm512_load_ps(q->dmin);
                    const int32_t* xp0 = (const int32_t*)x[(t+0)*nb+b].qs;
                    const int32_t* xp1 = (const int32_t*)x[(t+1)*nb+b].qs;
                    const int32_t* xp2 = (const int32_t*)x[(t+2)*nb+b].qs;
                    const int32_t* xp3 = (const int32_t*)x[(t+3)*nb+b].qs;
                    const int32_t* xp4 = (const int32_t*)x[(t+4)*nb+b].qs;
                    const int32_t* xp5 = (const int32_t*)x[(t+5)*nb+b].qs;
                    const int32_t* xp6 = (const int32_t*)x[(t+6)*nb+b].qs;
                    const int32_t* xp7 = (const int32_t*)x[(t+7)*nb+b].qs;
                    __m512i si0=_mm512_setzero_si512(), si1=_mm512_setzero_si512(), si2=_mm512_setzero_si512(), si3=_mm512_setzero_si512();
                    __m512i si4=_mm512_setzero_si512(), si5=_mm512_setzero_si512(), si6=_mm512_setzero_si512(), si7=_mm512_setzero_si512();
                    __m512i mi0=_mm512_setzero_si512(), mi1=_mm512_setzero_si512(), mi2=_mm512_setzero_si512(), mi3=_mm512_setzero_si512();
                    __m512i mi4=_mm512_setzero_si512(), mi5=_mm512_setzero_si512(), mi6=_mm512_setzero_si512(), mi7=_mm512_setzero_si512();

                    for (int pair = 0; pair < 4; pair++) {
                        __m512i al0=_mm512_setzero_si512(), al1=_mm512_setzero_si512(), al2=_mm512_setzero_si512(), al3=_mm512_setzero_si512();
                        __m512i al4=_mm512_setzero_si512(), al5=_mm512_setzero_si512(), al6=_mm512_setzero_si512(), al7=_mm512_setzero_si512();
                        __m512i ah0=_mm512_setzero_si512(), ah1=_mm512_setzero_si512(), ah2=_mm512_setzero_si512(), ah3=_mm512_setzero_si512();
                        __m512i ah4=_mm512_setzero_si512(), ah5=_mm512_setzero_si512(), ah6=_mm512_setzero_si512(), ah7=_mm512_setzero_si512();
                        int offl = pair * 16;
                        int offh = offl + 8;
                        for (int kg = 0; kg < 8; kg++) {
                            __m512i wp = _mm512_load_si512(q->qs[pair][kg]);
                            __m512i wl = _mm512_and_si512(wp, m4);
                            __m512i wh = _mm512_and_si512(_mm512_srli_epi16(wp, 4), m4);
                            al0 = _mm512_dpbusd_epi32(al0, wl, _mm512_set1_epi32(xp0[offl+kg]));
                            al1 = _mm512_dpbusd_epi32(al1, wl, _mm512_set1_epi32(xp1[offl+kg]));
                            al2 = _mm512_dpbusd_epi32(al2, wl, _mm512_set1_epi32(xp2[offl+kg]));
                            al3 = _mm512_dpbusd_epi32(al3, wl, _mm512_set1_epi32(xp3[offl+kg]));
                            al4 = _mm512_dpbusd_epi32(al4, wl, _mm512_set1_epi32(xp4[offl+kg]));
                            al5 = _mm512_dpbusd_epi32(al5, wl, _mm512_set1_epi32(xp5[offl+kg]));
                            al6 = _mm512_dpbusd_epi32(al6, wl, _mm512_set1_epi32(xp6[offl+kg]));
                            al7 = _mm512_dpbusd_epi32(al7, wl, _mm512_set1_epi32(xp7[offl+kg]));
                            ah0 = _mm512_dpbusd_epi32(ah0, wh, _mm512_set1_epi32(xp0[offh+kg]));
                            ah1 = _mm512_dpbusd_epi32(ah1, wh, _mm512_set1_epi32(xp1[offh+kg]));
                            ah2 = _mm512_dpbusd_epi32(ah2, wh, _mm512_set1_epi32(xp2[offh+kg]));
                            ah3 = _mm512_dpbusd_epi32(ah3, wh, _mm512_set1_epi32(xp3[offh+kg]));
                            ah4 = _mm512_dpbusd_epi32(ah4, wh, _mm512_set1_epi32(xp4[offh+kg]));
                            ah5 = _mm512_dpbusd_epi32(ah5, wh, _mm512_set1_epi32(xp5[offh+kg]));
                            ah6 = _mm512_dpbusd_epi32(ah6, wh, _mm512_set1_epi32(xp6[offh+kg]));
                            ah7 = _mm512_dpbusd_epi32(ah7, wh, _mm512_set1_epi32(xp7[offh+kg]));
                        }
                        __m512i scl = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2]));
                        __m512i sch = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2+1]));
                        __m512i mnl = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2]));
                        __m512i mnh = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2+1]));
                        #define UPD(SI, MI, AL, AH, TT) do { \
                            const int16_t* bs = x[(t+(TT))*nb+b].bsums + pair*4; \
                            (SI) = _mm512_add_epi32((SI), _mm512_add_epi32(_mm512_mullo_epi32((AL), scl), _mm512_mullo_epi32((AH), sch))); \
                            (MI) = _mm512_add_epi32((MI), _mm512_add_epi32(_mm512_mullo_epi32(_mm512_set1_epi32(bs[0]+bs[1]), mnl), _mm512_mullo_epi32(_mm512_set1_epi32(bs[2]+bs[3]), mnh))); \
                        } while(0)
                        UPD(si0,mi0,al0,ah0,0); UPD(si1,mi1,al1,ah1,1); UPD(si2,mi2,al2,ah2,2); UPD(si3,mi3,al3,ah3,3);
                        UPD(si4,mi4,al4,ah4,4); UPD(si5,mi5,al5,ah5,5); UPD(si6,mi6,al6,ah6,6); UPD(si7,mi7,al7,ah7,7);
                        #undef UPD
                    }
                    #define ACCF(F, SI, MI, TT) do { \
                        __m512 tmp = _mm512_fmsub_ps(d_vec, _mm512_cvtepi32_ps(SI), _mm512_mul_ps(dm_vec, _mm512_cvtepi32_ps(MI))); \
                        (F) = _mm512_fmadd_ps(_mm512_set1_ps(x[(t+(TT))*nb+b].d), tmp, (F)); \
                    } while(0)
                    ACCF(f0,si0,mi0,0); ACCF(f1,si1,mi1,1); ACCF(f2,si2,mi2,2); ACCF(f3,si3,mi3,3);
                    ACCF(f4,si4,mi4,4); ACCF(f5,si5,mi5,5); ACCF(f6,si6,mi6,6); ACCF(f7,si7,mi7,7);
                    #undef ACCF
                }
                _mm512_storeu_ps(out+(t+0)*rows+r0, f0); _mm512_storeu_ps(out+(t+1)*rows+r0, f1);
                _mm512_storeu_ps(out+(t+2)*rows+r0, f2); _mm512_storeu_ps(out+(t+3)*rows+r0, f3);
                _mm512_storeu_ps(out+(t+4)*rows+r0, f4); _mm512_storeu_ps(out+(t+5)*rows+r0, f5);
                _mm512_storeu_ps(out+(t+6)*rows+r0, f6); _mm512_storeu_ps(out+(t+7)*rows+r0, f7);
            }
            for (; t < n_tok; t++) {
                __m512 f0 = _mm512_setzero_ps();
                for (size_t b = 0; b < nb; b++) {
                    const q4k_p16_t* q = &wp[p * nb + b];
                    const int32_t* xp0 = (const int32_t*)x[t*nb+b].qs;
                    __m512i si0=_mm512_setzero_si512(), mi0=_mm512_setzero_si512();
                    for (int pair = 0; pair < 4; pair++) {
                        __m512i al0=_mm512_setzero_si512(), ah0=_mm512_setzero_si512();
                        int offl=pair*16, offh=offl+8;
                        for (int kg = 0; kg < 8; kg++) {
                            __m512i wv = _mm512_load_si512(q->qs[pair][kg]);
                            al0 = _mm512_dpbusd_epi32(al0, _mm512_and_si512(wv, m4), _mm512_set1_epi32(xp0[offl+kg]));
                            ah0 = _mm512_dpbusd_epi32(ah0, _mm512_and_si512(_mm512_srli_epi16(wv, 4), m4), _mm512_set1_epi32(xp0[offh+kg]));
                        }
                        const int16_t* bs = x[t*nb+b].bsums + pair*4;
                        si0 = _mm512_add_epi32(si0, _mm512_add_epi32(
                            _mm512_mullo_epi32(al0, _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2]))),
                            _mm512_mullo_epi32(ah0, _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2+1])))));
                        mi0 = _mm512_add_epi32(mi0, _mm512_add_epi32(
                            _mm512_mullo_epi32(_mm512_set1_epi32(bs[0]+bs[1]), _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2]))),
                            _mm512_mullo_epi32(_mm512_set1_epi32(bs[2]+bs[3]), _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2+1])))));
                    }
                    __m512 tmp = _mm512_fmsub_ps(_mm512_load_ps(q->d), _mm512_cvtepi32_ps(si0), _mm512_mul_ps(_mm512_load_ps(q->dmin), _mm512_cvtepi32_ps(mi0)));
                    f0 = _mm512_fmadd_ps(_mm512_set1_ps(x[t*nb+b].d), tmp, f0);
                }
                _mm512_storeu_ps(out+t*rows+r0, f0);
            }
        } else {
            /* 16 rows x 4 tokens (12 ZMM live — ZERO spills!) */
            size_t t = 0;
            for (; t + 4 <= n_tok; t += 4) {
                __m512 f0=_mm512_setzero_ps(), f1=_mm512_setzero_ps(), f2=_mm512_setzero_ps(), f3=_mm512_setzero_ps();
                for (size_t b = 0; b < nb; b++) {
                    const q4k_p16_t* q = &wp[p * nb + b];
                    const int32_t* xp0 = (const int32_t*)x[(t+0)*nb+b].qs;
                    const int32_t* xp1 = (const int32_t*)x[(t+1)*nb+b].qs;
                    const int32_t* xp2 = (const int32_t*)x[(t+2)*nb+b].qs;
                    const int32_t* xp3 = (const int32_t*)x[(t+3)*nb+b].qs;
                    __m512i si0=_mm512_setzero_si512(), si1=_mm512_setzero_si512(), si2=_mm512_setzero_si512(), si3=_mm512_setzero_si512();
                    __m512i mi0=_mm512_setzero_si512(), mi1=_mm512_setzero_si512(), mi2=_mm512_setzero_si512(), mi3=_mm512_setzero_si512();
                    for (int pair = 0; pair < 4; pair++) {
                        __m512i al0=_mm512_setzero_si512(), al1=_mm512_setzero_si512(), al2=_mm512_setzero_si512(), al3=_mm512_setzero_si512();
                        __m512i ah0=_mm512_setzero_si512(), ah1=_mm512_setzero_si512(), ah2=_mm512_setzero_si512(), ah3=_mm512_setzero_si512();
                        int offl=pair*16, offh=offl+8;
                        for (int kg = 0; kg < 8; kg++) {
                            __m512i wv = _mm512_load_si512(q->qs[pair][kg]);
                            __m512i wl = _mm512_and_si512(wv, m4);
                            __m512i wh = _mm512_and_si512(_mm512_srli_epi16(wv, 4), m4);
                            al0 = _mm512_dpbusd_epi32(al0, wl, _mm512_set1_epi32(xp0[offl+kg]));
                            al1 = _mm512_dpbusd_epi32(al1, wl, _mm512_set1_epi32(xp1[offl+kg]));
                            al2 = _mm512_dpbusd_epi32(al2, wl, _mm512_set1_epi32(xp2[offl+kg]));
                            al3 = _mm512_dpbusd_epi32(al3, wl, _mm512_set1_epi32(xp3[offl+kg]));
                            ah0 = _mm512_dpbusd_epi32(ah0, wh, _mm512_set1_epi32(xp0[offh+kg]));
                            ah1 = _mm512_dpbusd_epi32(ah1, wh, _mm512_set1_epi32(xp1[offh+kg]));
                            ah2 = _mm512_dpbusd_epi32(ah2, wh, _mm512_set1_epi32(xp2[offh+kg]));
                            ah3 = _mm512_dpbusd_epi32(ah3, wh, _mm512_set1_epi32(xp3[offh+kg]));
                        }
                        __m512i scl = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2]));
                        __m512i sch = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2+1]));
                        __m512i mnl = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2]));
                        __m512i mnh = _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2+1]));
                        for (int tt = 0; tt < 4; tt++) { (void)tt; }
                        #define UPD4(SI, MI, AL, AH, TT) do { \
                            const int16_t* bs = x[(t+(TT))*nb+b].bsums + pair*4; \
                            (SI) = _mm512_add_epi32((SI), _mm512_add_epi32(_mm512_mullo_epi32((AL), scl), _mm512_mullo_epi32((AH), sch))); \
                            (MI) = _mm512_add_epi32((MI), _mm512_add_epi32(_mm512_mullo_epi32(_mm512_set1_epi32(bs[0]+bs[1]), mnl), _mm512_mullo_epi32(_mm512_set1_epi32(bs[2]+bs[3]), mnh))); \
                        } while(0)
                        UPD4(si0,mi0,al0,ah0,0); UPD4(si1,mi1,al1,ah1,1); UPD4(si2,mi2,al2,ah2,2); UPD4(si3,mi3,al3,ah3,3);
                        #undef UPD4
                    }
                    __m512 d_vec = _mm512_load_ps(q->d), dm_vec = _mm512_load_ps(q->dmin);
                    f0 = _mm512_fmadd_ps(_mm512_set1_ps(x[(t+0)*nb+b].d), _mm512_fmsub_ps(d_vec, _mm512_cvtepi32_ps(si0), _mm512_mul_ps(dm_vec, _mm512_cvtepi32_ps(mi0))), f0);
                    f1 = _mm512_fmadd_ps(_mm512_set1_ps(x[(t+1)*nb+b].d), _mm512_fmsub_ps(d_vec, _mm512_cvtepi32_ps(si1), _mm512_mul_ps(dm_vec, _mm512_cvtepi32_ps(mi1))), f1);
                    f2 = _mm512_fmadd_ps(_mm512_set1_ps(x[(t+2)*nb+b].d), _mm512_fmsub_ps(d_vec, _mm512_cvtepi32_ps(si2), _mm512_mul_ps(dm_vec, _mm512_cvtepi32_ps(mi2))), f2);
                    f3 = _mm512_fmadd_ps(_mm512_set1_ps(x[(t+3)*nb+b].d), _mm512_fmsub_ps(d_vec, _mm512_cvtepi32_ps(si3), _mm512_mul_ps(dm_vec, _mm512_cvtepi32_ps(mi3))), f3);
                }
                _mm512_storeu_ps(out+(t+0)*rows+r0, f0); _mm512_storeu_ps(out+(t+1)*rows+r0, f1);
                _mm512_storeu_ps(out+(t+2)*rows+r0, f2); _mm512_storeu_ps(out+(t+3)*rows+r0, f3);
            }
        }
    }
}

/* Single-token GEMV using exact same q4k_p16_t layout (16 rows per panel, ZERO hsum!!) */
static void gemv_p16_vnni512(const q4k_p16_t* wp, const bdna_ggml_q8_k_t* x,
                             size_t rows, size_t cols, float* out) {
    size_t nb = cols / 256, np = rows / 16;
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (size_t p = 0; p < np; p++) {
        __m512 f0 = _mm512_setzero_ps();
        for (size_t b = 0; b < nb; b++) {
            const q4k_p16_t* q = &wp[p * nb + b];
            const int32_t* xp = (const int32_t*)x[b].qs;
            __m512i si = _mm512_setzero_si512(), mi = _mm512_setzero_si512();
            for (int pair = 0; pair < 4; pair++) {
                __m512i al = _mm512_setzero_si512(), ah = _mm512_setzero_si512();
                int offl = pair * 16, offh = offl + 8;
                for (int kg = 0; kg < 8; kg++) {
                    __m512i wv = _mm512_load_si512(q->qs[pair][kg]);
                    al = _mm512_dpbusd_epi32(al, _mm512_and_si512(wv, m4), _mm512_set1_epi32(xp[offl+kg]));
                    ah = _mm512_dpbusd_epi32(ah, _mm512_and_si512(_mm512_srli_epi16(wv, 4), m4), _mm512_set1_epi32(xp[offh+kg]));
                }
                const int16_t* bs = x[b].bsums + pair * 4;
                si = _mm512_add_epi32(si, _mm512_add_epi32(
                    _mm512_mullo_epi32(al, _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2]))),
                    _mm512_mullo_epi32(ah, _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair*2+1])))));
                mi = _mm512_add_epi32(mi, _mm512_add_epi32(
                    _mm512_mullo_epi32(_mm512_set1_epi32(bs[0]+bs[1]), _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2]))),
                    _mm512_mullo_epi32(_mm512_set1_epi32(bs[2]+bs[3]), _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair*2+1])))));
            }
            __m512 tmp = _mm512_fmsub_ps(_mm512_load_ps(q->d), _mm512_cvtepi32_ps(si), _mm512_mul_ps(_mm512_load_ps(q->dmin), _mm512_cvtepi32_ps(mi)));
            f0 = _mm512_fmadd_ps(_mm512_set1_ps(x[b].d), tmp, f0);
        }
        _mm512_storeu_ps(out + p * 16, f0);
    }
}

/* Scalar Q8_K reference */
static void gemm_scalar_ref(const bdna_ggml_q4_k_t* w, const bdna_ggml_q8_k_t* x,
                            size_t rows, size_t cols, size_t n_tok, float* out) {
    size_t nb = cols / 256;
    for (size_t t = 0; t < n_tok; t++) {
        for (size_t r = 0; r < rows; r++) {
            float sumf = 0.0f;
            for (size_t b = 0; b < nb; b++) {
                const bdna_ggml_q4_k_t* wb = &w[r * nb + b];
                const bdna_ggml_q8_k_t* xb = &x[t * nb + b];
                uint8_t sc[8], mn[8]; unpack_k4(wb->scales, sc, mn);
                int32_t si = 0, sm = 0;
                for (int pair = 0; pair < 4; pair++) {
                    int32_t d1 = 0, d2 = 0;
                    for (int l = 0; l < 32; l++) {
                        d1 += (wb->qs[pair*32+l] & 0x0F) * xb->qs[pair*64+l];
                        d2 += (wb->qs[pair*32+l] >> 4)   * xb->qs[pair*64+32+l];
                    }
                    si += sc[pair*2]*d1 + sc[pair*2+1]*d2;
                    sm += mn[pair*2]*(xb->bsums[pair*4]+xb->bsums[pair*4+1])
                        + mn[pair*2+1]*(xb->bsums[pair*4+2]+xb->bsums[pair*4+3]);
                }
                sumf += xb->d * (_cvtsh_ss(wb->d)*(float)si - _cvtsh_ss(wb->dmin)*(float)sm);
            }
            out[t * rows + r] = sumf;
        }
    }
}

int main(void) {
    const size_t rows = 1024, cols = 1024, nb = cols / 256, n_tok = 32;
    bdna_ggml_q4_k_t* w = aligned_alloc(64, (rows * nb * sizeof(bdna_ggml_q4_k_t) + 63) & ~63ULL);
    bdna_ggml_q8_k_t* x = aligned_alloc(64, (n_tok * nb * sizeof(bdna_ggml_q8_k_t) + 63) & ~63ULL);
    q4k_p16_t* wp = aligned_alloc(64, (rows / 16) * nb * sizeof(q4k_p16_t));
    float* ref = aligned_alloc(64, n_tok * rows * sizeof(float));
    float* tst = aligned_alloc(64, n_tok * rows * sizeof(float));

    uint32_t rng = 424242u;
    #define RND() (rng = rng * 1664525u + 1013904223u, (uint8_t)(rng >> 24))
    for (size_t i = 0; i < rows * nb; i++) {
        w[i].d = _cvtss_sh(0.01f, 0); w[i].dmin = _cvtss_sh(0.005f, 0);
        for (int k = 0; k < 12; k++) w[i].scales[k] = RND();
        for (int k = 0; k < 128; k++) w[i].qs[k] = RND();
    }
    for (size_t i = 0; i < n_tok * nb; i++) {
        x[i].d = 0.02f;
        for (int k = 0; k < 256; k++) x[i].qs[k] = (int8_t)(RND() - 128);
        for (int g = 0; g < 16; g++) { int s = 0; for (int l = 0; l < 16; l++) s += x[i].qs[g*16+l]; x[i].bsums[g] = (int16_t)s; }
    }
    double t0 = now_ns();
    repack_q4k_p16(w, rows, cols, wp);
    double trp = (now_ns() - t0) * 1e-6;
    printf("Q4_K 1024x1024 (%.2f MiB -> p16 %.2f MiB, +%.1f%%), repack = %.3f ms\n",
           (double)(rows*nb*144)/1048576.0, (double)((rows/16)*nb*sizeof(q4k_p16_t))/1048576.0,
           100.0*((double)((rows/16)*nb*sizeof(q4k_p16_t))/(double)(rows*nb*144)-1.0), trp);

    gemm_scalar_ref(w, x, rows, cols, n_tok, ref);

    /* Validate + bench GEMV */
    gemv_p16_vnni512(wp, x, rows, cols, tst);
    float e1 = 0; for (size_t r = 0; r < rows; r++) { float e = fabsf(tst[r] - ref[r]); if (e > e1) e1 = e; }
    gemv_p16_vnni512(wp, x, rows, cols, tst);
    t0 = now_ns();
    for (int it = 0; it < 200; it++) gemv_p16_vnni512(wp, x, rows, cols, tst);
    double dt1 = (now_ns() - t0) / 200.0;
    printf("GEMV   p16 16x1 (ZERO hsum!): %.3f ms | %6.2f GFLOP/s | %5.2f GB/s | max_err=%.2e\n",
           dt1*1e-6, (2.0*rows*cols)/dt1, (double)((rows/16)*nb*sizeof(q4k_p16_t))/dt1, e1);

    /* Validate + bench 16x4 and 16x8 */
    for (int tt = 0; tt < 2; tt++) {
        int tile_t = (tt == 0) ? 4 : 8;
        gemm_p16_vnni512_tile(wp, x, rows, cols, n_tok, tile_t, tst);
        float em = 0; for (size_t k = 0; k < n_tok * rows; k++) { float e = fabsf(tst[k] - ref[k]); if (e > em) em = e; }
        t0 = now_ns();
        for (int it = 0; it < 50; it++) gemm_p16_vnni512_tile(wp, x, rows, cols, n_tok, tile_t, tst);
        double dt = (now_ns() - t0) / 50.0;
        printf("GEMM   p16 16x%d (T=%2zu):      %.3f ms | %6.2f GFLOP/s | max_err=%.2e\n",
               tile_t, n_tok, dt*1e-6, (2.0*n_tok*rows*cols)/dt, em);
    }

    /* DRAM streaming check: 205 MiB real-scale Q4_K (p16 = 216 MiB) */
    const size_t n_rep = 360; /* 360 * 0.59 MiB = 213 MiB */
    size_t sz_p16 = (rows / 16) * nb * sizeof(q4k_p16_t);
    q4k_p16_t* big = aligned_alloc(64, n_rep * sz_p16);
    for (size_t i = 0; i < n_rep; i++) memcpy((uint8_t*)big + i * sz_p16, wp, sz_p16);
    t0 = now_ns();
    for (size_t i = 0; i < n_rep; i++) gemv_p16_vnni512((const q4k_p16_t*)((uint8_t*)big + i * sz_p16), x, rows, cols, tst);
    double dt_big1 = (now_ns() - t0) * 1e-6;
    printf("\nDRAM 213 MiB Q4_K (1T): GEMV p16 16x1 = %.2f ms (%.2f GB/s)\n", dt_big1, (double)(n_rep*sz_p16)/(dt_big1*1e6));

    t0 = now_ns();
    for (size_t i = 0; i < n_rep; i++) gemm_p16_vnni512_tile((const q4k_p16_t*)((uint8_t*)big + i * sz_p16), x, rows, cols, 28, 4, tst);
    double dt_big4 = (now_ns() - t0) * 1e-6;
    double flops28 = 2.0 * 28.0 * (double)n_rep * (double)rows * (double)cols;
    printf("DRAM 213 MiB Q4_K (1T): GEMM p16 16x4 (T=28) = %.2f ms (%.2f GFLOP/s -> ~%.1f tok/s Q4_K only!)\n",
           dt_big4, flops28/(dt_big4*1e6), 28.0 / (dt_big4 * 1e-3));

    t0 = now_ns();
    for (size_t i = 0; i < n_rep; i++) gemm_p16_vnni512_tile((const q4k_p16_t*)((uint8_t*)big + i * sz_p16), x, rows, cols, 28, 8, tst);
    double dt_big8 = (now_ns() - t0) * 1e-6;
    printf("DRAM 213 MiB Q4_K (1T): GEMM p16 16x8 (T=28) = %.2f ms (%.2f GFLOP/s -> ~%.1f tok/s Q4_K only!)\n",
           dt_big8, flops28/(dt_big8*1e6), 28.0 / (dt_big8 * 1e-3));

    free(big); free(tst); free(ref); free(wp); free(x); free(w);
    return 0;
}
