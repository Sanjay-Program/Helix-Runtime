#include "bdna_tensor.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>

void test_dense_ops() {
    int64_t shape[2] = {3, 4};
    bdna_tensor_t* t = bdna_tensor_create(shape, 2, BDNA_F32);
    assert(t != NULL);
    assert(t->ndim == 2);
    assert(t->shape[0] == 3);
    assert(t->shape[1] == 4);
    assert(t->stride[1] == 4); /* bytes for F32 */
    assert(t->stride[0] == 16); /* 4 * 4 bytes */

    /* Test fill and get/set */
    bdna_tensor_fill_f32(t, 2.5f);
    int64_t idx[2] = {1, 2};
    assert(fabsf(bdna_tensor_get_f32(t, idx) - 2.5f) < 1e-5f);
    bdna_tensor_set_f32(t, idx, 7.0f);
    assert(fabsf(bdna_tensor_get_f32(t, idx) - 7.0f) < 1e-5f);

    /* Test zeros, ones, eye */
    bdna_tensor_zeros(t);
    assert(fabsf(bdna_tensor_get_f32(t, idx)) < 1e-5f);
    bdna_tensor_ones(t);
    assert(fabsf(bdna_tensor_get_f32(t, idx) - 1.0f) < 1e-5f);

    int64_t sq[2] = {4, 4};
    bdna_tensor_t* eye = bdna_tensor_create(sq, 2, BDNA_F32);
    bdna_tensor_eye(eye);
    int64_t d0[2] = {0, 0}; int64_t d1[2] = {1, 1};
    assert(fabsf(bdna_tensor_get_f32(eye, d0) - 1.0f) < 1e-5f);
    assert(fabsf(bdna_tensor_get_f32(eye, d1) - 1.0f) < 1e-5f);
    int64_t d01[2] = {0, 1};
    assert(fabsf(bdna_tensor_get_f32(eye, d01)) < 1e-5f);

    bdna_tensor_free(t);
    bdna_tensor_free(eye);
}

void test_zero_copy_ops() {
    int64_t shape[3] = {2, 3, 4};
    bdna_tensor_t* t = bdna_tensor_create(shape, 3, BDNA_F32);
    
    /* Set values sequentially */
    float* data = (float*)t->data;
    for (int i = 0; i < 24; i++) data[i] = (float)i;

    /* 1. View */
    int64_t off[3] = {0, 1, 0};
    int64_t vshape[3] = {2, 2, 4};
    bdna_tensor_t* view = bdna_tensor_view(t, off, vshape, 3);
    assert(view != NULL);
    assert(view->data == (float*)t->data + 4); /* Offset by 1 in dim 1 (stride is 4 floats) */
    
    /* 2. Reshape */
    int64_t rshape[2] = {6, 4};
    assert(bdna_tensor_reshape(t, rshape, 2) == BDNA_OK);
    assert(t->ndim == 2);
    assert(t->shape[0] == 6 && t->shape[1] == 4);

    /* 3. Transpose */
    assert(bdna_tensor_transpose(t, 0, 1) == BDNA_OK);
    assert(t->shape[0] == 4 && t->shape[1] == 6);
    /* Data should not have moved */
    assert(t->data == data);
    
    /* Verify get gives transposed coordinate */
    int64_t idx_t[2] = {2, 1}; /* Originally row 1, col 2 -> index 1*4 + 2 = 6 */
    assert(fabsf(bdna_tensor_get_f32(t, idx_t) - 6.0f) < 1e-5f);

    /* 4. Slice */
    bdna_tensor_t slice;
    assert(bdna_tensor_slice(&slice, t, 0, 1, 3) == BDNA_OK);
    assert(slice.shape[0] == 2);
    
    bdna_tensor_free(t);
}

void test_sparse_ops() {
    int64_t shape[2] = {100, 100};
    bdna_tensor_t* csr = bdna_tensor_create_sparse_csr(shape, 50, BDNA_F32);
    assert(csr != NULL);
    assert(csr->layout == BDNA_LAYOUT_SPARSE_CSR);
    assert(csr->nnz == 50);
    assert(csr->row_ptrs != NULL);
    assert(csr->col_indices != NULL);
    bdna_tensor_free(csr);
}

int main() {
    bdna_init();
    printf("BDNA version: %s\n", bdna_version());

    test_dense_ops();
    test_zero_copy_ops();
    test_sparse_ops();

    printf("All tensor tests PASSED\n");
    bdna_deinit();
    return 0;
}
