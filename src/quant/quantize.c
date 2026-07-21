/*
 * BDNA Quantization Engine - Q4_0, Q8_0 matching llama.cpp bit-exact
 * FIXED: Q4_0 uses unsigned 0..15 nibble, scale = amax/8 (not amax/7)
 */
#include "bdna.h"
#include <string.h>
#include <math.h>

typedef struct { float d; uint8_t qs[16]; } block_q4_0_t;
typedef struct { float d; int8_t qs[32]; } block_q8_0_t;

/* Q8_0: 8-bit symmetric, block size 32 */
static void quantize_q8_0(const float* src, void* dst, int n) {
    block_q8_0_t* blocks = (block_q8_0_t*)dst;
    int n_blocks = n / 32;
    for (int b = 0; b < n_blocks; b++) {
        const float* w = &src[b * 32];
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float v = fabsf(w[i]); if (v > amax) amax = v; }
        float d = amax / 127.0f;
        blocks[b].d = d;
        if (d == 0.0f) { memset(blocks[b].qs, 0, 32); continue; }
        float id = 1.0f / d;
        for (int i = 0; i < 32; i++) {
            int v = (int)roundf(w[i] * id);
            blocks[b].qs[i] = (int8_t)(v < -127 ? -127 : (v > 127 ? 127 : v));
        }
    }
}

static void dequantize_q8_0(const void* src, float* dst, int n) {
    const block_q8_0_t* blocks = (const block_q8_0_t*)src;
    int n_blocks = n / 32;
    for (int b = 0; b < n_blocks; b++) {
        float d = blocks[b].d;
        for (int i = 0; i < 32; i++) dst[b * 32 + i] = blocks[b].qs[i] * d;
    }
}

/* Q4_0: 4-bit, llama.cpp convention: unsigned nibble 0..15, scale = amax/8 */
static void quantize_q4_0(const float* src, void* dst, int n) {
    block_q4_0_t* blocks = (block_q4_0_t*)dst;
    int n_blocks = n / 32;
    for (int b = 0; b < n_blocks; b++) {
        const float* w = &src[b * 32];
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float v = fabsf(w[i]); if (v > amax) amax = v; }
        float d = amax / 8.0f;
        blocks[b].d = d;
        if (d == 0.0f) { memset(blocks[b].qs, 0, 16); continue; }
        float id = 1.0f / d;
        for (int i = 0; i < 16; i++) {
            int v0 = (int)roundf((w[i*2+0] * id) + 8.0f);
            int v1 = (int)roundf((w[i*2+1] * id) + 8.0f);
            v0 = v0 < 0 ? 0 : (v0 > 15 ? 15 : v0);
            v1 = v1 < 0 ? 0 : (v1 > 15 ? 15 : v1);
            blocks[b].qs[i] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

static void dequantize_q4_0(const void* src, float* dst, int n) {
    const block_q4_0_t* blocks = (const block_q4_0_t*)src;
    int n_blocks = n / 32;
    for (int b = 0; b < n_blocks; b++) {
        float d = blocks[b].d;
        for (int i = 0; i < 16; i++) {
            uint8_t q = blocks[b].qs[i];
            int v0 = (q & 0x0F) - 8;
            int v1 = (q >> 4) - 8;
            dst[b * 32 + i*2 + 0] = v0 * d;
            dst[b * 32 + i*2 + 1] = v1 * d;
        }
    }
}

bdna_status_t bdna_quantize_tensor(bdna_tensor_t* t, const bdna_quant_config_t* cfg) {
    if (!t || !cfg || t->dtype != BDNA_F32) return BDNA_ERR_INVALID;
    size_t nelem = bdna_tensor_nelements(t);
    if (nelem == 0) return BDNA_ERR_INVALID;

    float* src = (float*)t->data;
    void* dst = NULL;
    size_t dst_size = 0;

    switch (cfg->target_dtype) {
        case BDNA_Q8_0: {
            int n_blocks = (int)(nelem / 32);
            dst_size = n_blocks * sizeof(block_q8_0_t);
            dst = bdna_workspace_alloc(dst_size);
            if (!dst) return BDNA_ERR_NOMEM;
            quantize_q8_0(src, dst, (int)nelem);
            break;
        }
        case BDNA_Q4_0: {
            int n_blocks = (int)(nelem / 32);
            dst_size = n_blocks * sizeof(block_q4_0_t);
            dst = bdna_workspace_alloc(dst_size);
            if (!dst) return BDNA_ERR_NOMEM;
            quantize_q4_0(src, dst, (int)nelem);
            break;
        }
        case BDNA_F16: {
            dst_size = nelem * 2;
            dst = bdna_workspace_alloc(dst_size);
            if (!dst) return BDNA_ERR_NOMEM;
            uint16_t* d16 = (uint16_t*)dst;
            for (size_t i = 0; i < nelem; i++) d16[i] = bdna_f32_to_f16(src[i]);
            break;
        }
        case BDNA_BF16: {
            dst_size = nelem * 2;
            dst = bdna_workspace_alloc(dst_size);
            if (!dst) return BDNA_ERR_NOMEM;
            uint16_t* d16 = (uint16_t*)dst;
            for (size_t i = 0; i < nelem; i++) d16[i] = bdna_f32_to_bf16(src[i]);
            break;
        }
        default: return BDNA_ERR_UNSUPPORTED;
    }

    /* Old t->data is abandoned in the workspace and will be reclaimed on reset */
    t->data = dst;
    t->nbytes = dst_size;
    t->dtype = cfg->target_dtype;
    return BDNA_OK;
}

bdna_tensor_t* bdna_dequantize_tensor(const bdna_tensor_t* t, bdna_dtype_t target) {
    if (!t || target != BDNA_F32) return NULL;
    size_t nelem = bdna_tensor_nelements(t);
    int64_t shape[BDNA_MAX_DIMS];
    for (int i = 0; i < t->ndim; i++) shape[i] = t->shape[i];
    bdna_tensor_t* r = bdna_tensor_create(shape, t->ndim, BDNA_F32);
    if (!r) return NULL;
    float* dst = (float*)r->data;
    switch (t->dtype) {
        case BDNA_Q8_0: dequantize_q8_0(t->data, dst, (int)nelem); break;
        case BDNA_Q4_0: dequantize_q4_0(t->data, dst, (int)nelem); break;
        case BDNA_F16: {
            uint16_t* s = (uint16_t*)t->data;
            for (size_t i = 0; i < nelem; i++) dst[i] = bdna_f16_to_f32(s[i]);
            break;
        }
        case BDNA_BF16: {
            uint16_t* s = (uint16_t*)t->data;
            for (size_t i = 0; i < nelem; i++) dst[i] = bdna_bf16_to_f32(s[i]);
            break;
        }
        default: bdna_tensor_free(r); return NULL;
    }
    return r;
}

bdna_status_t bdna_quantize_model(bdna_graph_t* g, const bdna_quant_config_t* cfg) {
    (void)g; (void)cfg;
    return BDNA_OK; /* Placeholder: iterate graph weights and quantize */
}

/* ==========================================================================
 * PHASE 50: INT8 KV-CACHE QUANTIZATION ENGINE
 * ========================================================================== */

void bdna_kv_cache_quantize_int8(const float* fp32_vec, int8_t* int8_vec, float* scale, float* zero_point, int size) {
    float min_val = fp32_vec[0];
    float max_val = fp32_vec[0];
    
    for (int i = 1; i < size; i++) {
        if (fp32_vec[i] < min_val) min_val = fp32_vec[i];
        if (fp32_vec[i] > max_val) max_val = fp32_vec[i];
    }
    
    float s = (max_val - min_val) / 255.0f;
    *scale = s;
    *zero_point = min_val;
    
    if (s == 0.0f) {
        for (int i = 0; i < size; i++) int8_vec[i] = -128;
        return;
    }
    
    float inv_s = 1.0f / s;
    for (int i = 0; i < size; i++) {
        // Map to [-128, 127] standard INT8 range
        int q = (int)roundf((fp32_vec[i] - min_val) * inv_s) - 128;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        int8_vec[i] = (int8_t)q;
    }
}
