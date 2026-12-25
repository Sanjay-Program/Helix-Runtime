/*
 * BDNA Tensor Core - Zero-Copy Tensor Runtime (Phases 1-3)
 * Allocations are strictly delegated to the Memory Runtime (workspaces / arenas).
 */

#include "bdna_tensor.h"
#include <string.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* ==========================================================================
 * INTERNAL HELPERS
 * ========================================================================== */
static inline size_t compute_nelem(const int64_t* shape, int ndim) {
    size_t n = 1;
    for (int i = 0; i < ndim; i++) n *= (size_t)shape[i];
    return n;
}

static inline size_t compute_nbytes(const int64_t* shape, int ndim, bdna_dtype_t dtype) {
    size_t nelem = compute_nelem(shape, ndim);
    size_t base = nelem * bdna_dtype_size(dtype);
    /* Round up to 64 bytes for cache-line alignment */
    return (base + 63) & ~63ULL;
}

static inline void compute_strides(int64_t* stride, const int64_t* shape, int ndim, bdna_dtype_t dtype) {
    size_t es = bdna_dtype_size(dtype);
    if (ndim == 0) return;
    stride[ndim - 1] = (int64_t)es;
    for (int i = ndim - 2; i >= 0; i--) {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
}

/* ==========================================================================
 * TENSOR CREATION
 * ========================================================================== */
bdna_tensor_t* bdna_tensor_create_in_arena(bdna_allocator_t* arena, const int64_t* shape, int ndim, bdna_dtype_t dtype) {
    assert(ndim > 0 && ndim <= BDNA_MAX_DIMS);
    assert(shape != NULL);

    /* Allocate metadata struct from the provided arena or default workspace */
    bdna_tensor_t* t = NULL;
    if (arena) {
        t = (bdna_tensor_t*)bdna_allocator_alloc(arena, sizeof(bdna_tensor_t), 64);
    } else {
        t = (bdna_tensor_t*)bdna_workspace_alloc(sizeof(bdna_tensor_t));
    }
    if (!t) return NULL;
    memset(t, 0, sizeof(bdna_tensor_t));

    t->ndim = ndim;
    t->dtype = dtype;
    t->layout = BDNA_LAYOUT_DENSE_C;

    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    for (int i = ndim; i < BDNA_MAX_DIMS; i++) t->shape[i] = 1;

    compute_strides(t->stride, t->shape, ndim, dtype);
    t->nbytes = compute_nbytes(shape, ndim, dtype);
    
    /* Allocate the contiguous data buffer */
    if (t->nbytes > 0) {
        if (arena) {
            t->data = bdna_allocator_alloc(arena, t->nbytes, 64);
        } else {
            t->data = bdna_workspace_alloc(t->nbytes);
        }
        memset(t->data, 0, t->nbytes); // ALWAYS ZERO INITIALIZE (Phase 28 fix)
    }
    
    if (!t->data) return NULL;

    return t;
}

bdna_tensor_t* bdna_tensor_create(const int64_t* shape, int ndim, bdna_dtype_t dtype) {
    return bdna_tensor_create_in_arena(NULL, shape, ndim, dtype);
}

bdna_tensor_t* bdna_tensor_create_1d(int64_t d0, bdna_dtype_t dtype) {
    int64_t s[1] = {d0}; return bdna_tensor_create(s, 1, dtype);
}
bdna_tensor_t* bdna_tensor_create_2d(int64_t d0, int64_t d1, bdna_dtype_t dtype) {
    int64_t s[2] = {d0, d1}; return bdna_tensor_create(s, 2, dtype);
}
bdna_tensor_t* bdna_tensor_create_3d(int64_t d0, int64_t d1, int64_t d2, bdna_dtype_t dtype) {
    int64_t s[3] = {d0, d1, d2}; return bdna_tensor_create(s, 3, dtype);
}
bdna_tensor_t* bdna_tensor_create_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3, bdna_dtype_t dtype) {
    int64_t s[4] = {d0, d1, d2, d3}; return bdna_tensor_create(s, 4, dtype);
}

bdna_tensor_t* bdna_tensor_create_sparse_csr(const int64_t* shape, int64_t nnz, bdna_dtype_t dtype) {
    /* Must be 2D for CSR */
    if (shape == NULL) return NULL;
    
    bdna_tensor_t* t = (bdna_tensor_t*)bdna_workspace_alloc(sizeof(bdna_tensor_t));
    if (!t) return NULL;
    memset(t, 0, sizeof(bdna_tensor_t));

    t->ndim = 2;
    t->dtype = dtype;
    t->layout = BDNA_LAYOUT_SPARSE_CSR;
    t->shape[0] = shape[0];
    t->shape[1] = shape[1];
    t->nnz = nnz;

    /* Values */
    t->nbytes = nnz * bdna_dtype_size(dtype);
    t->data = bdna_workspace_alloc(t->nbytes);
    
    /* Pointers & Indices */
    t->row_ptrs = (int32_t*)bdna_workspace_alloc((shape[0] + 1) * sizeof(int32_t));
    t->col_indices = (int32_t*)bdna_workspace_alloc(nnz * sizeof(int32_t));

    if (!t->data || !t->row_ptrs || !t->col_indices) return NULL;
    return t;
}

bdna_tensor_t* bdna_tensor_to_block_sparse(const bdna_tensor_t* dense, int block_size, float sparsity_threshold) {
    if (dense->ndim != 2 || dense->layout != BDNA_LAYOUT_DENSE_C || dense->dtype != BDNA_F32) {
        return NULL;
    }
    
    int64_t rows = dense->shape[0];
    int64_t cols = dense->shape[1];
    
    if (rows % block_size != 0 || cols % block_size != 0) {
        return NULL; // Must be perfectly divisible for this simplified impl
    }
    
    int num_row_blocks = rows / block_size;
    int num_col_blocks = cols / block_size;
    
    int max_blocks = num_row_blocks * num_col_blocks;
    int* temp_row_indices = (int*)malloc(max_blocks * sizeof(int));
    int* temp_col_indices = (int*)malloc(max_blocks * sizeof(int));
    
    float* src_data = (float*)dense->data;
    int active_blocks = 0;
    
    for (int r = 0; r < num_row_blocks; r++) {
        for (int c = 0; c < num_col_blocks; c++) {
            // Check sparsity of this block
            int nnz = 0;
            for (int br = 0; br < block_size; br++) {
                for (int bc = 0; bc < block_size; bc++) {
                    float val = src_data[(r * block_size + br) * cols + (c * block_size + bc)];
                    if (val != 0.0f) nnz++;
                }
            }
            
            float sparsity = 1.0f - ((float)nnz / (block_size * block_size));
            if (sparsity <= sparsity_threshold || nnz > 0) {
                temp_row_indices[active_blocks] = r;
                temp_col_indices[active_blocks] = c;
                active_blocks++;
            }
        }
    }
    
    bdna_tensor_t* t = (bdna_tensor_t*)bdna_workspace_alloc(sizeof(bdna_tensor_t));
    memset(t, 0, sizeof(bdna_tensor_t));
    t->shape[0] = rows;
    t->shape[1] = cols;
    t->stride[0] = cols;
    t->stride[1] = 1;
    t->ndim = 2;
    t->dtype = BDNA_F32;
    t->layout = BDNA_LAYOUT_BLOCK_SPARSE;
    t->block_size = block_size;
    t->num_blocks = active_blocks;
    
    t->block_row_indices = (int32_t*)bdna_aligned_malloc(active_blocks * sizeof(int32_t), 64);
    t->block_col_indices = (int32_t*)bdna_aligned_malloc(active_blocks * sizeof(int32_t), 64);
    memcpy(t->block_row_indices, temp_row_indices, active_blocks * sizeof(int32_t));
    memcpy(t->block_col_indices, temp_col_indices, active_blocks * sizeof(int32_t));
    
    t->nbytes = active_blocks * block_size * block_size * sizeof(float);
    if (t->nbytes > 0) {
        t->data = bdna_aligned_malloc(t->nbytes, 64);
        memset(t->data, 0, t->nbytes); // ALWAYS ZERO INITIALIZE (Phase 28 fix)
    }
    
    float* dst_data = (float*)t->data;
    int offset = 0;
    for (int i = 0; i < active_blocks; i++) {
        int r = t->block_row_indices[i];
        int c = t->block_col_indices[i];
        for (int br = 0; br < block_size; br++) {
            for (int bc = 0; bc < block_size; bc++) {
                dst_data[offset++] = src_data[(r * block_size + br) * cols + (c * block_size + bc)];
            }
        }
    }
    
    free(temp_row_indices);
    free(temp_col_indices);
    
    return t;
}

/* Phase 29: Sub-1-Bit Quantization (Ternary / BitNet 1.58b) */
bdna_tensor_t* bdna_tensor_to_ternary(bdna_tensor_t* t) {
    if (!t || t->dtype != BDNA_F32 || t->layout != BDNA_LAYOUT_DENSE_C) return NULL;
    
    int64_t num_elements = 1;
    for (int i = 0; i < t->ndim; i++) num_elements *= t->shape[i];
    
    float* src_data = (float*)t->data;
    
    // 1. Calculate Mean Absolute Value (Gamma)
    float sum_abs = 0.0f;
    for (int64_t i = 0; i < num_elements; i++) {
        sum_abs += fabsf(src_data[i]);
    }
    float gamma = sum_abs / (float)num_elements;
    if (gamma < 1e-9f) gamma = 1e-9f; // prevent div by zero
    
    // 2. Quantize to {-1, 0, 1} and pack into int8_t (4 values per byte)
    // -1 = 3 (11), 0 = 0 (00), 1 = 1 (01)
    if (num_elements <= 0 || num_elements > (INT64_MAX - 3) / 4) return NULL;
    int64_t packed_size = (num_elements + 3) / 4;
    int8_t* packed_data = (int8_t*)bdna_aligned_malloc((size_t)packed_size, 64);
    if (!packed_data) return NULL;
    memset(packed_data, 0, (size_t)packed_size);
    
    for (int64_t i = 0; i < num_elements; i++) {
        float val = src_data[i] / gamma;
        int quantized = 0;
        if (val > 0.5f) quantized = 1;       // 01
        else if (val < -0.5f) quantized = 3; // 11
        
        int byte_idx = i / 4;
        int bit_shift = (i % 4) * 2;
        
        packed_data[byte_idx] |= (quantized << bit_shift);
    }
    
    // 3. Replace FP32 data with Packed Ternary Data
    // Do NOT call free(t->data) because it was allocated in the custom memory arena!
    t->data = packed_data;
    t->nbytes = packed_size;
    t->layout = BDNA_LAYOUT_TERNARY;
    t->ternary_scale = gamma;
    
    return t;
}

/* ==========================================================================
 * ZERO-COPY VIEWS
 * ========================================================================== */
bdna_tensor_t* bdna_tensor_view(const bdna_tensor_t* parent, const int64_t* offset,
                                 const int64_t* shape, int ndim) {
    assert(parent && offset && shape);
    assert(ndim > 0 && ndim <= BDNA_MAX_DIMS);

    bdna_tensor_t* v = (bdna_tensor_t*)bdna_workspace_alloc(sizeof(bdna_tensor_t));
    if (!v) return NULL;
    memset(v, 0, sizeof(bdna_tensor_t));

    v->ndim = ndim;
    v->dtype = parent->dtype;
    v->layout = parent->layout;

    for (int i = 0; i < ndim; i++) v->shape[i] = shape[i];
    for (int i = ndim; i < BDNA_MAX_DIMS; i++) v->shape[i] = 1;

    size_t byte_off = 0;
    for (int i = 0; i < parent->ndim && i < ndim; i++) {
        byte_off += (size_t)offset[i] * (size_t)parent->stride[i];
    }
    v->data = (uint8_t*)parent->data + byte_off;

    for (int i = 0; i < ndim; i++) v->stride[i] = parent->stride[i];
    v->nbytes = compute_nbytes(shape, ndim, parent->dtype);

    return v;
}

bdna_status_t bdna_tensor_reshape(bdna_tensor_t* t, const int64_t* new_shape, int new_ndim) {
    if (!t || !bdna_tensor_is_contiguous(t)) return BDNA_ERR_INVALID;
    size_t old_elem = bdna_tensor_nelements(t);
    size_t new_elem = compute_nelem(new_shape, new_ndim);
    if (old_elem != new_elem) return BDNA_ERR_SHAPE;
    
    t->ndim = new_ndim;
    for (int i = 0; i < new_ndim; i++) t->shape[i] = new_shape[i];
    for (int i = new_ndim; i < BDNA_MAX_DIMS; i++) t->shape[i] = 1;
    compute_strides(t->stride, t->shape, new_ndim, t->dtype);
    return BDNA_OK;
}

bdna_status_t bdna_tensor_transpose(bdna_tensor_t* t, int dim0, int dim1) {
    if (!t || dim0 >= t->ndim || dim1 >= t->ndim) return BDNA_ERR_INVALID;
    if (dim0 == dim1) return BDNA_OK;
    
    int64_t tmp_s = t->shape[dim0];
    t->shape[dim0] = t->shape[dim1];
    t->shape[dim1] = tmp_s;
    
    int64_t tmp_st = t->stride[dim0];
    t->stride[dim0] = t->stride[dim1];
    t->stride[dim1] = tmp_st;
    
    return BDNA_OK;
}

bdna_status_t bdna_tensor_slice(bdna_tensor_t* out, const bdna_tensor_t* in, int dim, int64_t start, int64_t end) {
    if (!out || !in || dim >= in->ndim) return BDNA_ERR_INVALID;
    if (start < 0 || end > in->shape[dim] || start >= end) return BDNA_ERR_INVALID;
    
    *out = *in; /* copy meta */
    out->shape[dim] = end - start;
    size_t byte_off = start * in->stride[dim];
    out->data = (uint8_t*)in->data + byte_off;
    out->nbytes = compute_nbytes(out->shape, out->ndim, out->dtype);
    return BDNA_OK;
}

/* ==========================================================================
 * LIFECYCLE (LEGACY)
 * ========================================================================== */
void bdna_tensor_retain(bdna_tensor_t* t) {
    (void)t; /* Handled by Arena memory tier */
}

void bdna_tensor_free(bdna_tensor_t* t) {
    (void)t; /* Handled by Arena memory tier */
}

/* ==========================================================================
 * METADATA
 * ========================================================================== */
size_t bdna_tensor_nelements(const bdna_tensor_t* t) {
    if (!t) return 0;
    return compute_nelem(t->shape, t->ndim);
}

size_t bdna_tensor_nbytes(const bdna_tensor_t* t) {
    return t ? t->nbytes : 0;
}

bool bdna_tensor_is_contiguous(const bdna_tensor_t* t) {
    if (!t || t->layout != BDNA_LAYOUT_DENSE_C) return false;
    size_t es = bdna_dtype_size(t->dtype);
    int64_t expected = (int64_t)es;
    for (int i = t->ndim - 1; i >= 0; i--) {
        if (t->stride[i] != expected) return false;
        expected *= t->shape[i];
    }
    return true;
}

void bdna_tensor_copy(bdna_tensor_t* dst, const bdna_tensor_t* src) {
    if (!dst || !src) return;
    size_t n = bdna_tensor_nelements(src);
    size_t bytes = n * bdna_dtype_size(src->dtype);
    if (bdna_tensor_is_contiguous(src) && bdna_tensor_is_contiguous(dst)) {
        memcpy(dst->data, src->data, bytes);
    } else {
        /* Strided copy - scalar fallback */
        for (size_t i = 0; i < n; i++) {
            ((float*)dst->data)[i] = ((const float*)src->data)[i];
        }
    }
}

/* ==========================================================================
 * DATA ACCESS
 * ========================================================================== */
float bdna_tensor_get_f32(const bdna_tensor_t* t, const int64_t* idx) {
    assert(t && t->dtype == BDNA_F32);
    size_t off = 0;
    for (int i = 0; i < t->ndim; i++) off += (size_t)idx[i] * (size_t)t->stride[i];
    return ((float*)t->data)[off / sizeof(float)];
}

void bdna_tensor_set_f32(bdna_tensor_t* t, const int64_t* idx, float v) {
    assert(t && t->dtype == BDNA_F32);
    size_t off = 0;
    for (int i = 0; i < t->ndim; i++) off += (size_t)idx[i] * (size_t)t->stride[i];
    ((float*)t->data)[off / sizeof(float)] = v;
}

/* ==========================================================================
 * INITIALIZATION
 * ========================================================================== */
void bdna_tensor_zeros(bdna_tensor_t* t) {
    if (t) memset(t->data, 0, t->nbytes);
}

void bdna_tensor_ones(bdna_tensor_t* t) {
    if (!t) return;
    size_t n = bdna_tensor_nelements(t);
    if (t->dtype == BDNA_F32) {
        float* d = (float*)t->data;
        for (size_t i = 0; i < n; i++) d[i] = 1.0f;
    }
}

void bdna_tensor_eye(bdna_tensor_t* t) {
    if (!t || t->ndim < 2) return;
    bdna_tensor_zeros(t);
    int64_t n = (t->shape[0] < t->shape[1]) ? t->shape[0] : t->shape[1];
    if (t->dtype == BDNA_F32) {
        float* d = (float*)t->data;
        for (int64_t i = 0; i < n; i++) {
            size_t off = i * (size_t)t->stride[0] + i * (size_t)t->stride[1];
            d[off / sizeof(float)] = 1.0f;
        }
    }
}

void bdna_tensor_fill_f32(bdna_tensor_t* t, float v) {
    if (!t || t->dtype != BDNA_F32) return;
    size_t n = bdna_tensor_nelements(t);
    float* d = (float*)t->data;
    for (size_t i = 0; i < n; i++) d[i] = v;
}

/* xorshift64* RNG */
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static inline uint64_t xorshift64s(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return g_rng * 0x2545F4914F6CDD1DULL;
}
static inline float randf01(void) {
    return (float)(xorshift64s() >> 11) * (1.0f / (1ULL << 53));
}

void bdna_tensor_uniform(bdna_tensor_t* t, float min, float max) {
    if (!t) return;
    size_t n = bdna_tensor_nelements(t);
    float range = max - min;
    if (t->dtype == BDNA_F32) {
        float* d = (float*)t->data;
        for (size_t i = 0; i < n; i++) d[i] = min + randf01() * range;
    }
}

void bdna_tensor_randn(bdna_tensor_t* t, float mean, float std) {
    if (!t || t->dtype != BDNA_F32) return;
    size_t n = bdna_tensor_nelements(t);
    float* d = (float*)t->data;
    for (size_t i = 0; i < n; i += 2) {
        float u1 = randf01();
        float u2 = randf01();
        float r = sqrtf(-2.0f * logf(u1 + 1e-7f));
        float theta = 6.28318530718f * u2;
        d[i] = mean + std * r * cosf(theta);
        if (i + 1 < n) d[i + 1] = mean + std * r * sinf(theta);
    }
}

/* ==========================================================================
 * DEBUG
 * ========================================================================== */
void bdna_print_tensor(const bdna_tensor_t* t, const char* name) {
    if (!t) { printf("%s: (null)\n", name ? name : "tensor"); return; }
    printf("%s: shape=(", name ? name : "tensor");
    for (int i = 0; i < t->ndim; i++) {
        printf("%ld%s", t->shape[i], (i < t->ndim - 1) ? "," : "");
    }
    printf("), dtype=%d, layout=%d, contiguous=%s\n",
           t->dtype, t->layout, bdna_tensor_is_contiguous(t) ? "true" : "false");
}

const char* bdna_strerror(bdna_status_t s) {
    switch (s) {
        case BDNA_OK: return "OK";
        case BDNA_ERR_NOMEM: return "Out of memory";
        case BDNA_ERR_SHAPE: return "Shape mismatch";
        case BDNA_ERR_DTYPE: return "Data type mismatch";
        case BDNA_ERR_DEVICE: return "Device error";
        case BDNA_ERR_IO: return "I/O error";
        case BDNA_ERR_INVALID: return "Invalid argument";
        case BDNA_ERR_UNSUPPORTED: return "Unsupported";
        case BDNA_ERR_QUANT: return "Quantization error";
        case BDNA_ERR_BACKEND: return "Backend error";
        case BDNA_ERR_TIMEOUT: return "Timeout";
        case BDNA_ERR_CORRUPT: return "Corrupt data";
        case BDNA_ERR_ALIGN: return "Alignment error";
        case BDNA_ERR_BUSY: return "Context is busy";
        default: return "Unknown";
    }
}

void bdna_init(void) {
    g_rng = (uint64_t)time(NULL) ^ 0xDEADBEEFCAFEBABEULL;
    bdna_memory_init();
}

void bdna_deinit(void) {
    bdna_memory_deinit();
}

const char* bdna_version(void) { return "0.1.0-experimental"; }
