#ifndef BDNA_QWEN_QUANT_H
#define BDNA_QWEN_QUANT_H

#include "bdna_gguf.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BDNA_GGML_QK_K 256

/* Exact GGML binary block layouts (sizes verified via _Static_assert). */
typedef struct {
    uint16_t d;       /* IEEE-754 fp16 delta */
    uint8_t qs[16];   /* 32 x 4-bit nibbles */
} bdna_ggml_q4_0_t;

typedef struct {
    uint16_t d;       /* fp16 delta */
    uint16_t m;       /* fp16 min */
    uint8_t qs[16];   /* 32 x 4-bit nibbles */
} bdna_ggml_q4_1_t;

typedef struct {
    uint16_t d;       /* fp16 delta */
    int8_t qs[32];    /* 32 x int8 */
} bdna_ggml_q8_0_t;

typedef struct {
    uint16_t d;          /* fp16 super-block scale */
    uint16_t dmin;       /* fp16 super-block min */
    uint8_t scales[12];  /* 8 x 6-bit scales & mins packed */
    uint8_t qs[128];     /* 256 x 4-bit values */
} bdna_ggml_q4_k_t;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
} bdna_ggml_q5_k_t;

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} bdna_ggml_q6_k_t;

/* Exact GGML Q8_K activation quantization block (292 bytes / 256 elems). */
typedef struct {
    float d;            /* super-block delta */
    int8_t qs[256];     /* quantized signed int8 activations */
    int16_t bsums[16];  /* sum of qs in each group of 16 elements */
} bdna_ggml_q8_k_t;

typedef enum {
    BDNA_QKERNEL_AUTO        = 0,
    BDNA_QKERNEL_SCALAR      = 1,
    BDNA_QKERNEL_AVX2_F32    = 2,
    BDNA_QKERNEL_AVX2_I8     = 3,
    BDNA_QKERNEL_AVX512_VNNI = 4
} bdna_qkernel_mode_t;

/* Conversion helpers (IEEE-754 binary16 / bfloat16 <-> binary32). */
float bdna_ggml_fp16_to_fp32(uint16_t h);
uint16_t bdna_ggml_fp32_to_fp16(float f);
float bdna_ggml_bf16_to_fp32(uint16_t b);

/* Dequantizes n elements (must be a multiple of block size) into dst. */
bdna_status_t bdna_ggml_dequantize_row(uint32_t type, const void* src,
                                       float* dst, size_t n);

/* Quantizes n elements (multiple of 256) into Q8_K blocks. */
bdna_status_t bdna_ggml_quantize_row_q8_k(const float* src,
                                          bdna_ggml_q8_k_t* dst, size_t n);

/* Dot product of one quantized row (n elems) with an F32 vector x. */
float bdna_ggml_vec_dot_f32_scalar(uint32_t type, const void* w_row,
                                   const float* x, size_t n);
float bdna_ggml_vec_dot_f32(uint32_t type, const void* w_row,
                            const float* x, size_t n);

/* Integer dot product of one quantized row with Q8_K activations. */
float bdna_ggml_vec_dot_q8k_scalar(uint32_t type, const void* w_row,
                                   const bdna_ggml_q8_k_t* x, size_t n);
float bdna_ggml_vec_dot_q8k(uint32_t type, const void* w_row,
                            const bdna_ggml_q8_k_t* x, size_t n);

/* Kernel selection & capability queries. */
int bdna_ggml_quant_avx2_enabled(void);
int bdna_ggml_quant_vnni_enabled(void);
void bdna_ggml_quant_set_force_scalar(int force_scalar);
void bdna_ggml_quant_set_kernel_mode(bdna_qkernel_mode_t mode);
bdna_qkernel_mode_t bdna_ggml_quant_active_mode(void);
const char* bdna_ggml_quant_mode_name(bdna_qkernel_mode_t mode);

/* Single-token matvec: out[row_start..row_end) = W * x. */
bdna_status_t bdna_ggml_matvec_rows(uint32_t type, const uint8_t* w,
                                    const float* x, float* out,
                                    size_t row_start, size_t row_end,
                                    size_t cols);

/* Single-token Q8_K matvec: out[row_start..row_end) = W * x_q8k. */
bdna_status_t bdna_ggml_matvec_q8k_rows(uint32_t type, const uint8_t* w,
                                        const bdna_ggml_q8_k_t* x, float* out,
                                        size_t row_start, size_t row_end,
                                        size_t cols);

/* Batched prefill GEMM: reads each W row once for n_tok Q8_K tokens!
 * out[(t) * out_stride + r] for t in [0..n_tok), r in [row_start..row_end). */
bdna_status_t bdna_ggml_matmul_q8k_rows(uint32_t type, const uint8_t* w,
                                        const bdna_ggml_q8_k_t* x_batch,
                                        size_t n_tok, size_t x_stride_blocks,
                                        float* out, size_t out_stride,
                                        size_t row_start, size_t row_end,
                                        size_t cols);

/* AVX2+FMA fast paths (isolated translation unit). */
#if defined(BDNA_HAVE_AVX2_KERNELS)
void bdna_ggml_quantize_row_q8_k_avx2(const float* src, bdna_ggml_q8_k_t* dst, size_t n);
float bdna_ggml_vec_dot_q4_k_f32_avx2(const void* w_row, const float* x, size_t n);
float bdna_ggml_vec_dot_q6_k_f32_avx2(const void* w_row, const float* x, size_t n);
float bdna_ggml_vec_dot_q8_0_f32_avx2(const void* w_row, const float* x, size_t n);
float bdna_ggml_vec_dot_f16_f32_avx2(const void* w_row, const float* x, size_t n);
float bdna_ggml_vec_dot_f32_f32_avx2(const void* w_row, const float* x, size_t n);

float bdna_ggml_vec_dot_q4_k_q8_k_avx2(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n);
float bdna_ggml_vec_dot_q5_k_q8_k_avx2(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n);
float bdna_ggml_vec_dot_q6_k_q8_k_avx2(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n);
void bdna_ggml_vec_dot4_q4_k_q8_k_avx2(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]);
void bdna_ggml_vec_dot4_q6_k_q8_k_avx2(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]);
#endif

/* AVX-512 VNNI fast paths (isolated translation unit). */
#if defined(BDNA_HAVE_AVX512_VNNI_KERNELS)
float bdna_ggml_vec_dot_q4_k_q8_k_vnni(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n);
float bdna_ggml_vec_dot_q5_k_q8_k_vnni(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n);
float bdna_ggml_vec_dot_q6_k_q8_k_vnni(const void* w_row, const bdna_ggml_q8_k_t* x, size_t n);
void bdna_ggml_vec_dot4_q4_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]);
void bdna_ggml_vec_dot4_q6_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x0,
                                       const bdna_ggml_q8_k_t* x1,
                                       const bdna_ggml_q8_k_t* x2,
                                       const bdna_ggml_q8_k_t* x3,
                                       size_t n, float out[4]);
void bdna_ggml_vec_dot8_q4_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x_batch,
                                       size_t x_stride_blocks,
                                       size_t n, float out[8]);
void bdna_ggml_vec_dot8_q6_k_q8_k_vnni(const void* w_row,
                                       const bdna_ggml_q8_k_t* x_batch,
                                       size_t x_stride_blocks,
                                       size_t n, float out[8]);
void bdna_ggml_matvec4_q4_k_q8_k_vnni(const uint8_t* w, size_t row_bytes,
                                      const bdna_ggml_q8_k_t* x,
                                      size_t n, float out[4]);
void bdna_ggml_matvec4_q6_k_q8_k_vnni(const uint8_t* w, size_t row_bytes,
                                      const bdna_ggml_q8_k_t* x,
                                      size_t n, float out[4]);

/* Helix 3.0: 16-row cacheline-aligned repacked broadcast-VPDPBUSD engine. */
size_t bdna_ggml_repack_p16_bytes(uint32_t type, size_t rows, size_t cols);
void* bdna_ggml_repack_p16(uint32_t type, const void* src, size_t rows, size_t cols,
                           size_t* out_bytes);
void* bdna_ggml_repack_p16_streamed(uint32_t type, const void* src, size_t rows, size_t cols,
                                    size_t* out_bytes,
                                    void (*release_cb)(const void* ptr, size_t bytes));
bdna_status_t bdna_ggml_matmul_p16_rows(uint32_t type, const void* w_p16,
                                        const bdna_ggml_q8_k_t* x_batch,
                                        size_t n_tok, size_t x_stride_blocks,
                                        float* out, size_t out_stride,
                                        size_t row_start, size_t row_end,
                                        size_t cols);
#endif

#ifdef __cplusplus
}
#endif

#endif /* BDNA_QWEN_QUANT_H */
