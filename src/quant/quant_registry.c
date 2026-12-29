#include "quant_registry.h"
#include "bdna_gguf.h"

#include <string.h>

static const helix_quant_desc_t k_quants[HELIX_QT_COUNT] = {
    { HELIX_QT_F32, "F32", BDNA_GGML_TYPE_F32, 1, 4, 32.0f, 0, 0, 1, 4, "f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2 | HELIX_QHW_VK_SPIRV,
      1e-5f, 0.99999f, HELIX_QSTATUS_VERIFIED_HW, "Reference IEEE-754 binary32" },
    { HELIX_QT_F16, "F16", BDNA_GGML_TYPE_F16, 1, 2, 16.0f, 0, 0, 1, 2, "f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2,
      1e-2f, 0.9999f, HELIX_QSTATUS_CPU_ONLY, "IEEE-754 half precision (KV cache + weights)" },
    { HELIX_QT_BF16, "BF16", BDNA_GGML_TYPE_BF16, 1, 2, 16.0f, 0, 0, 1, 2, "f32",
      HELIX_QHW_CPU_SCALAR,
      5e-2f, 0.999f, HELIX_QSTATUS_CPU_ONLY, "Brain Float16 scalar decode path" },
    { HELIX_QT_FP8_E4M3, "FP8_E4M3", -1, 1, 1, 8.0f, 1, 0, 0, 1, "f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "Requires CUDA SM89+/ROCm MI300 hardware" },
    { HELIX_QT_FP8_E5M2, "FP8_E5M2", -1, 1, 1, 8.0f, 1, 0, 0, 1, "f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "Requires CUDA SM89+/ROCm MI300 hardware" },
    { HELIX_QT_INT8, "INT8", BDNA_GGML_TYPE_I8, 1, 1, 8.0f, 1, 0, 0, 1, "i32->f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_LAYOUT_ONLY, "Generic signed 8-bit descriptor" },
    { HELIX_QT_Q8_0, "Q8_0", BDNA_GGML_TYPE_Q8_0, 32, 34, 8.5f, 1, 0, 32, 2, "f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2 | HELIX_QHW_VK_SPIRV,
      1e-3f, 0.99999f, HELIX_QSTATUS_VERIFIED_HW, "Verified CPU + Intel UHD GT2 Vulkan SPIR-V" },
    { HELIX_QT_Q4_0, "Q4_0", BDNA_GGML_TYPE_Q4_0, 32, 18, 4.5f, 1, 0, 32, 2, "f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2,
      1e-2f, 0.999f, HELIX_QSTATUS_CPU_ONLY, "GGML legacy 4-bit symmetric block" },
    { HELIX_QT_Q4_1, "Q4_1", BDNA_GGML_TYPE_Q4_1, 32, 20, 5.0f, 1, 1, 32, 2, "f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2,
      1e-2f, 0.999f, HELIX_QSTATUS_CPU_ONLY, "GGML legacy 4-bit scale+min block" },
    { HELIX_QT_Q5_0, "Q5_0", BDNA_GGML_TYPE_Q5_0, 32, 22, 5.5f, 1, 0, 32, 2, "f32",
      HELIX_QHW_CPU_SCALAR,
      1e-2f, 0.999f, HELIX_QSTATUS_CPU_ONLY, "GGML legacy 5-bit symmetric block" },
    { HELIX_QT_Q5_1, "Q5_1", BDNA_GGML_TYPE_Q5_1, 32, 24, 6.0f, 1, 1, 32, 2, "f32",
      HELIX_QHW_CPU_SCALAR,
      1e-2f, 0.999f, HELIX_QSTATUS_CPU_ONLY, "GGML legacy 5-bit scale+min block" },
    { HELIX_QT_Q4_K, "Q4_K", BDNA_GGML_TYPE_Q4_K, 256, 144, 4.5f, 1, 1, 32, 4, "i32->f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2 | HELIX_QHW_CPU_AVX512_VNNI | HELIX_QHW_VK_SPIRV,
      5e-3f, 0.9999f, HELIX_QSTATUS_VERIFIED_HW, "Primary format: p16 VNNI CPU + Vulkan SPIR-V" },
    { HELIX_QT_Q5_K, "Q5_K", BDNA_GGML_TYPE_Q5_K, 256, 176, 5.5f, 1, 1, 32, 4, "i32->f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2,
      5e-3f, 0.9999f, HELIX_QSTATUS_CPU_ONLY, "GGML K-quant 5-bit super-block" },
    { HELIX_QT_Q6_K, "Q6_K", BDNA_GGML_TYPE_Q6_K, 256, 210, 6.5625f, 1, 0, 16, 2, "i32->f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2 | HELIX_QHW_CPU_AVX512_VNNI | HELIX_QHW_VK_SPIRV,
      5e-3f, 0.9999f, HELIX_QSTATUS_VERIFIED_HW, "LM head & attn_v: p16 VNNI CPU + Vulkan SPIR-V" },
    { HELIX_QT_Q8_K, "Q8_K", BDNA_GGML_TYPE_Q8_K, 256, 292, 9.125f, 1, 0, 16, 4, "i32->f32",
      HELIX_QHW_CPU_SCALAR | HELIX_QHW_CPU_AVX2 | HELIX_QHW_CPU_AVX512_VNNI,
      5e-3f, 0.9999f, HELIX_QSTATUS_CPU_ONLY, "Activation quantization format for K-quant dot products" },
    { HELIX_QT_GPTQ_INT4, "GPTQ_INT4", -1, 0, 0, 4.0f, 1, 1, 128, 4, "f16/f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "External Safetensors format; not yet implemented" },
    { HELIX_QT_AWQ_INT4, "AWQ_INT4", -1, 0, 0, 4.0f, 1, 1, 128, 4, "f16/f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "External Safetensors format; not yet implemented" },
    { HELIX_QT_EXL2, "EXL2", -1, 0, 0, 4.0f, 1, 0, 0, 4, "f16/f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "Variable-bitrate format; not yet implemented" },
    { HELIX_QT_NVFP4, "NVFP4", -1, 0, 0, 4.0f, 1, 0, 16, 16, "f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "Requires NVIDIA Blackwell Tensor Cores" },
    { HELIX_QT_MXFP8, "MXFP8", -1, 32, 33, 8.25f, 1, 0, 32, 16, "f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "Microscaling FP8; not yet implemented" },
    { HELIX_QT_MXFP4, "MXFP4", -1, 32, 17, 4.25f, 1, 0, 32, 16, "f32",
      0, 0.0f, 0.0f, HELIX_QSTATUS_PLANNED, "Microscaling FP4; not yet implemented" }
};

size_t helix_quant_count(void) { return HELIX_QT_COUNT; }

const helix_quant_desc_t* helix_quant_get(helix_quant_id_t id) {
    if ((int)id < 0 || id >= HELIX_QT_COUNT) return NULL;
    return &k_quants[id];
}

const helix_quant_desc_t* helix_quant_from_ggml(uint32_t ggml_type) {
    for (size_t i = 0; i < HELIX_QT_COUNT; i++) {
        if (k_quants[i].ggml_type >= 0 && (uint32_t)k_quants[i].ggml_type == ggml_type) {
            return &k_quants[i];
        }
    }
    return NULL;
}

const helix_quant_desc_t* helix_quant_find(const char* name) {
    if (!name || !name[0]) return NULL;
    for (size_t i = 0; i < HELIX_QT_COUNT; i++) {
        if (strcmp(k_quants[i].name, name) == 0) return &k_quants[i];
    }
    return NULL;
}

int helix_quant_supported_on(helix_quant_id_t id, uint32_t hw_flag) {
    const helix_quant_desc_t* d = helix_quant_get(id);
    if (!d || hw_flag == 0) return 0;
    return (d->hw_mask & hw_flag) == hw_flag;
}

const char* helix_quant_status_name(helix_quant_status_t status) {
    switch (status) {
        case HELIX_QSTATUS_PLANNED:     return "planned";
        case HELIX_QSTATUS_LAYOUT_ONLY: return "layout_only";
        case HELIX_QSTATUS_CPU_ONLY:    return "cpu_only";
        case HELIX_QSTATUS_VERIFIED_HW: return "verified_hw";
        default:                        return "unknown";
    }
}

helix_status_t helix_quant_row_bytes(helix_quant_id_t id, uint64_t cols, uint64_t* out_bytes) {
    if (!out_bytes || cols == 0) return HELIX_ERR_INVALID;
    *out_bytes = 0;
    const helix_quant_desc_t* d = helix_quant_get(id);
    if (!d) return HELIX_ERR_INVALID;
    if (d->block_elems == 0 || d->block_bytes == 0) return HELIX_ERR_UNSUPPORTED;
    if (cols % d->block_elems != 0) return HELIX_ERR_INVALID;
    uint64_t n_blocks = cols / d->block_elems;
    if (n_blocks > UINT64_MAX / d->block_bytes) return HELIX_ERR_OVERFLOW;
    *out_bytes = n_blocks * d->block_bytes;
    return HELIX_OK;
}
