#ifndef BDNA_TENSOR_H
#define BDNA_TENSOR_H

#include "bdna.h" /* For bdna_dtype_t and constants */
#include "bdna_memory.h"
#include <stdbool.h>
#include <stdint.h>

#define BDNA_MAX_DIMS 8
#define BDNA_MAX_TENSOR_NAME 64

typedef struct bdna_allocator bdna_allocator_t;

typedef enum {
    BDNA_LAYOUT_DENSE_C,      /* Row-major (C-style) */
    BDNA_LAYOUT_DENSE_F,      /* Column-major (Fortran-style) */
    BDNA_LAYOUT_SPARSE_CSR,   /* Compressed Sparse Row */
    BDNA_LAYOUT_SPARSE_COO,   /* Coordinate list */
    BDNA_LAYOUT_BLOCK_SPARSE, /* Compressed Block-Sparse (Phase 26) */
    BDNA_LAYOUT_TERNARY       /* Phase 29: BitNet 1.58b Sub-1-Bit Layout */
} bdna_tensor_layout_t;

typedef struct bdna_tensor {
    void*          data;
    int64_t        shape[BDNA_MAX_DIMS];
    int64_t        stride[BDNA_MAX_DIMS];
    int            ndim;
    bdna_dtype_t   dtype;
    size_t         nbytes;
    bdna_tensor_layout_t layout;

    /* Sparse specific metadata */
    int64_t        nnz;
    int32_t*       row_ptrs;
    int32_t*       col_indices;
    
    /* Block Sparse metadata (Phase 26) */
    int            block_size;
    int64_t        num_blocks;
    int32_t*       block_row_indices;
    int32_t*       block_col_indices;

    /* Phase 29: Ternary Metadata */
    float          ternary_scale; /* Common scaling factor for BitNet */

    char           name[BDNA_MAX_TENSOR_NAME];
} bdna_tensor_t;

/* Tensor Creation (Allocates from thread-local workspace) */
bdna_tensor_t* bdna_tensor_create(const int64_t* shape, int ndim, bdna_dtype_t dtype);
bdna_tensor_t* bdna_tensor_create_1d(int64_t d0, bdna_dtype_t dtype);
bdna_tensor_t* bdna_tensor_create_2d(int64_t d0, int64_t d1, bdna_dtype_t dtype);
bdna_tensor_t* bdna_tensor_create_3d(int64_t d0, int64_t d1, int64_t d2, bdna_dtype_t dtype);
bdna_tensor_t* bdna_tensor_create_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3, bdna_dtype_t dtype);

/* Explicit Arena Allocation */
bdna_tensor_t* bdna_tensor_create_in_arena(bdna_allocator_t* arena, const int64_t* shape, int ndim, bdna_dtype_t dtype);

/* Graph/Sparse API */
bdna_tensor_t* bdna_tensor_create_sparse_csr(const int64_t* shape, int64_t nnz, bdna_dtype_t dtype);
bdna_tensor_t* bdna_tensor_to_block_sparse(const bdna_tensor_t* dense, int block_size, float sparsity_threshold);

/* Zero-Copy View Manipulation (Metadata allocated from workspace) */
bdna_tensor_t* bdna_tensor_view(const bdna_tensor_t* parent, const int64_t* offset, const int64_t* shape, int ndim);

bdna_status_t bdna_tensor_reshape(bdna_tensor_t* t, const int64_t* new_shape, int new_ndim);
bdna_status_t bdna_tensor_transpose(bdna_tensor_t* t, int dim0, int dim1);
bdna_status_t bdna_tensor_slice(bdna_tensor_t* out, const bdna_tensor_t* in, int dim, int64_t start, int64_t end);

/* Legacy Lifecycle (No-op in zero-copy architecture) */
void bdna_tensor_free(bdna_tensor_t* t);
void bdna_tensor_retain(bdna_tensor_t* t);

/* Metadata & Access */
size_t bdna_tensor_nelements(const bdna_tensor_t* t);
size_t bdna_tensor_nbytes(const bdna_tensor_t* t);
bool bdna_tensor_is_contiguous(const bdna_tensor_t* t);
void bdna_tensor_copy(bdna_tensor_t* dst, const bdna_tensor_t* src);

float bdna_tensor_get_f32(const bdna_tensor_t* t, const int64_t* idx);
void  bdna_tensor_set_f32(bdna_tensor_t* t, const int64_t* idx, float v);

void bdna_tensor_zeros(bdna_tensor_t* t);
void bdna_tensor_ones(bdna_tensor_t* t);
void bdna_tensor_eye(bdna_tensor_t* t);
void bdna_tensor_randn(bdna_tensor_t* t, float mean, float std);
void bdna_tensor_uniform(bdna_tensor_t* t, float min, float max);
void bdna_tensor_fill_f32(bdna_tensor_t* t, float v);
void bdna_print_tensor(const bdna_tensor_t* t, const char* name);

#endif /* BDNA_TENSOR_H */
