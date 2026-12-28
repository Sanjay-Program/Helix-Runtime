#define _POSIX_C_SOURCE 200809L
/*
 * Helix 3.1 Stage A Experiment:
 *   Pure 256-bit AVX-512VL+VNNI (8 rows/YMM, p8) vs. 512-bit AVX-512VNNI (16 rows/ZMM, p16)
 *   sustained 1T & 4T throughput on Intel Core i3-1125G4 (Tiger Lake-LP, 15W TDP).
 *
 * Compile:
 *   gcc -O3 -std=c17 -Iinclude -pthread -mavx512f -mavx512bw -mavx512vl -mavx512vnni \
 *       -mf16c benchmarks/kernels/bench_p8_vs_p16_4t.c -o /tmp/bench_p8_vs_p16_4t -lm
 */
#include "bdna_qwen_quant.h"
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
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

typedef struct __attribute__((aligned(32))) {
    float d[8], dmin[8];
    uint8_t sc[8][8], mn[8][8];
    uint8_t qs[4][8][32];
} q4k_p8_t; /* 1216B */

typedef struct __attribute__((aligned(64))) {
    float d[16], dmin[16];
    uint8_t sc[8][16], mn[8][16];
    uint8_t qs[4][8][64];
} q4k_p16_t; /* 2432B */

typedef struct {
    int mode; /* 8 or 16 */
    const void* w;
    const bdna_ggml_q8_k_t* x;
    float* out;
    size_t np0, np1, nb, n_tok, n_mats, mat_stride;
} task_t;

static void run_p8(const q4k_p8_t* wp, const bdna_ggml_q8_k_t* x, size_t p0, size_t p1, size_t nb, float* out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (size_t p = p0; p < p1; p++) {
        __m256 f0 = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; b++) {
            const q4k_p8_t* q = &wp[p * nb + b];
            const int32_t* xp = (const int32_t*)x[b].qs;
            __m256i si = _mm256_setzero_si256(), mi = _mm256_setzero_si256();
            for (int pair = 0; pair < 4; pair++) {
                __m256i al = _mm256_setzero_si256(), ah = _mm256_setzero_si256();
                int offl = pair * 16, offh = offl + 8;
                for (int kg = 0; kg < 8; kg++) {
                    __m256i wv = _mm256_load_si256((const __m256i*)q->qs[pair][kg]);
                    al = _mm256_dpbusd_epi32(al, _mm256_and_si256(wv, m4), _mm256_set1_epi32(xp[offl + kg]));
                    ah = _mm256_dpbusd_epi32(ah, _mm256_and_si256(_mm256_srli_epi16(wv, 4), m4), _mm256_set1_epi32(xp[offh + kg]));
                }
                const int16_t* bs = x[b].bsums + pair * 4;
                si = _mm256_add_epi32(si, _mm256_add_epi32(
                    _mm256_mullo_epi32(al, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)q->sc[pair * 2]))),
                    _mm256_mullo_epi32(ah, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)q->sc[pair * 2 + 1])))));
                mi = _mm256_add_epi32(mi, _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_set1_epi32(bs[0]+bs[1]), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)q->mn[pair * 2]))),
                    _mm256_mullo_epi32(_mm256_set1_epi32(bs[2]+bs[3]), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)q->mn[pair * 2 + 1])))));
            }
            f0 = _mm256_fmadd_ps(_mm256_set1_ps(x[b].d),
                 _mm256_fmsub_ps(_mm256_load_ps(q->d), _mm256_cvtepi32_ps(si),
                                 _mm256_mul_ps(_mm256_load_ps(q->dmin), _mm256_cvtepi32_ps(mi))), f0);
        }
        _mm256_storeu_ps(out + p * 8, f0);
    }
}

static void run_p16(const q4k_p16_t* wp, const bdna_ggml_q8_k_t* x, size_t p0, size_t p1, size_t nb, float* out) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (size_t p = p0; p < p1; p++) {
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
                    al = _mm512_dpbusd_epi32(al, _mm512_and_si512(wv, m4), _mm512_set1_epi32(xp[offl + kg]));
                    ah = _mm512_dpbusd_epi32(ah, _mm512_and_si512(_mm512_srli_epi16(wv, 4), m4), _mm512_set1_epi32(xp[offh + kg]));
                }
                const int16_t* bs = x[b].bsums + pair * 4;
                si = _mm512_add_epi32(si, _mm512_add_epi32(
                    _mm512_mullo_epi32(al, _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair * 2]))),
                    _mm512_mullo_epi32(ah, _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->sc[pair * 2 + 1])))));
                mi = _mm512_add_epi32(mi, _mm512_add_epi32(
                    _mm512_mullo_epi32(_mm512_set1_epi32(bs[0]+bs[1]), _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair * 2]))),
                    _mm512_mullo_epi32(_mm512_set1_epi32(bs[2]+bs[3]), _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)q->mn[pair * 2 + 1])))));
            }
            f0 = _mm512_fmadd_ps(_mm512_set1_ps(x[b].d),
                 _mm512_fmsub_ps(_mm512_load_ps(q->d), _mm512_cvtepi32_ps(si),
                                 _mm512_mul_ps(_mm512_load_ps(q->dmin), _mm512_cvtepi32_ps(mi))), f0);
        }
        _mm512_storeu_ps(out + p * 16, f0);
    }
}

static void* worker(void* arg) {
    task_t* t = (task_t*)arg;
    for (size_t m = 0; m < t->n_mats; m++) {
        const uint8_t* ptr = (const uint8_t*)t->w + m * t->mat_stride;
        if (t->mode == 8) run_p8((const q4k_p8_t*)ptr, t->x, t->np0, t->np1, t->nb, t->out);
        else              run_p16((const q4k_p16_t*)ptr, t->x, t->np0, t->np1, t->nb, t->out);
    }
    return NULL;
}

static void run_bench(int mode, const void* big, size_t mat_stride, size_t n_mats,
                      const bdna_ggml_q8_k_t* x, size_t rows, size_t nb, int nt, float* out) {
    size_t np = rows / (size_t)mode;
    size_t pc = (np + (size_t)nt - 1) / (size_t)nt;
    pthread_t th[8];
    task_t tk[8];
    const int reps = 10;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < nt; i++) {
            tk[i] = (task_t){ mode, big, x, out, (size_t)i * pc,
                              ((size_t)(i + 1) * pc < np) ? (size_t)(i + 1) * pc : np,
                              nb, 1, n_mats, mat_stride };
            if (i > 0) pthread_create(&th[i], NULL, worker, &tk[i]);
        }
        worker(&tk[0]);
        for (int i = 1; i < nt; i++) pthread_join(th[i], NULL);
    }
    double dt = (now_ms() - t0) / reps;
    double gbps = (double)(n_mats * mat_stride) / (dt * 1e6);
    printf("  p%-2d (%db) %dT sustained 213 MiB DRAM: %6.2f ms | %5.2f GB/s\n",
           mode, mode == 8 ? 256 : 512, nt, dt, gbps);
}

int main(void) {
    const size_t rows = 1024, nb = 4, n_mats = 360;
    size_t sz8 = (rows / 8) * nb * sizeof(q4k_p8_t);
    size_t sz16 = (rows / 16) * nb * sizeof(q4k_p16_t);
    void* b8 = aligned_alloc(64, n_mats * sz8);
    void* b16 = aligned_alloc(64, n_mats * sz16);
    bdna_ggml_q8_k_t* x = aligned_alloc(64, ((nb * sizeof(bdna_ggml_q8_k_t)) + 63) & ~63ULL);
    float* out = aligned_alloc(64, rows * sizeof(float));
    memset(b8, 0x33, n_mats * sz8);
    memset(b16, 0x33, n_mats * sz16);
    memset(x, 1, nb * sizeof(bdna_ggml_q8_k_t));
    printf("Helix 3.1 Stage A: 256-bit (p8) vs 512-bit (p16) sustained DRAM GEMV\n");
    for (int nt = 1; nt <= 4; nt *= 2) {
        run_bench(8,  b8,  sz8,  n_mats, x, rows, nb, nt, out);
        run_bench(16, b16, sz16, n_mats, x, rows, nb, nt, out);
    }
    free(out); free(x); free(b16); free(b8);
    return 0;
}
