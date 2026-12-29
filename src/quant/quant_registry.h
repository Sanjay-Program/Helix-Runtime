#ifndef HELIX_QUANT_REGISTRY_H
#define HELIX_QUANT_REGISTRY_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_QT_F32       = 0,
    HELIX_QT_F16       = 1,
    HELIX_QT_BF16      = 2,
    HELIX_QT_FP8_E4M3  = 3,
    HELIX_QT_FP8_E5M2  = 4,
    HELIX_QT_INT8      = 5,
    HELIX_QT_Q8_0      = 6,
    HELIX_QT_Q4_0      = 7,
    HELIX_QT_Q4_1      = 8,
    HELIX_QT_Q5_0      = 9,
    HELIX_QT_Q5_1      = 10,
    HELIX_QT_Q4_K      = 11,
    HELIX_QT_Q5_K      = 12,
    HELIX_QT_Q6_K      = 13,
    HELIX_QT_Q8_K      = 14,
    HELIX_QT_GPTQ_INT4 = 15,
    HELIX_QT_AWQ_INT4  = 16,
    HELIX_QT_EXL2      = 17,
    HELIX_QT_NVFP4     = 18,
    HELIX_QT_MXFP8     = 19,
    HELIX_QT_MXFP4     = 20,
    HELIX_QT_COUNT
} helix_quant_id_t;

typedef enum {
    HELIX_QSTATUS_PLANNED     = 0,
    HELIX_QSTATUS_LAYOUT_ONLY = 1,
    HELIX_QSTATUS_CPU_ONLY    = 2,
    HELIX_QSTATUS_VERIFIED_HW = 3
} helix_quant_status_t;

#define HELIX_QHW_CPU_SCALAR      (1u << 0)
#define HELIX_QHW_CPU_AVX2        (1u << 1)
#define HELIX_QHW_CPU_AVX512_VNNI (1u << 2)
#define HELIX_QHW_CPU_ARM_NEON    (1u << 3)
#define HELIX_QHW_VK_SPIRV        (1u << 4)
#define HELIX_QHW_CUDA_TC         (1u << 5)
#define HELIX_QHW_ROCM_WMMA       (1u << 6)
#define HELIX_QHW_INTEL_XMX       (1u << 7)

typedef struct {
    helix_quant_id_t id;
    const char* name;
    int32_t ggml_type;          /* -1 when not a GGML binary format */
    uint32_t block_elems;       /* 0 if variable/external layout */
    uint32_t block_bytes;       /* 0 if variable/external layout */
    float bits_per_weight;
    int has_scale;
    int has_zero_point;
    uint32_t group_size;
    uint32_t alignment;
    const char* accum_type;     /* "f32", "i32->f32", "f16/f32", etc. */
    uint32_t hw_mask;           /* HELIX_QHW_* actually implemented */
    float max_abs_tol;
    float min_cos_tol;
    helix_quant_status_t status;
    const char* notes;
} helix_quant_desc_t;

size_t helix_quant_count(void);
const helix_quant_desc_t* helix_quant_get(helix_quant_id_t id);
const helix_quant_desc_t* helix_quant_from_ggml(uint32_t ggml_type);
const helix_quant_desc_t* helix_quant_find(const char* name);
int helix_quant_supported_on(helix_quant_id_t id, uint32_t hw_flag);
const char* helix_quant_status_name(helix_quant_status_t status);

/* Strictly computes exact byte size for one row of `cols` elements.
 * Rejects unsupported/variable formats, non-multiples of block_elems, and overflow. */
helix_status_t helix_quant_row_bytes(helix_quant_id_t id, uint64_t cols, uint64_t* out_bytes);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_QUANT_REGISTRY_H */
