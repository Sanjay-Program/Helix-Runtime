#include "bdna.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>

typedef struct bdna_value {
    int id;
    int64_t shape[BDNA_MAX_DIMS];
    int ndim;
    bdna_dtype_t dtype;
    bdna_tensor_t* tensor;
    void* producer;
    int ref_count;
    char name[BDNA_MAX_TENSOR_NAME];
    bool is_constant;
} bdna_value_impl_t;

int main() {
    bdna_init();
    bdna_graph_t* g = bdna_graph_create(NULL);
    assert(g != NULL);

    int64_t s2[2] = {4, 4};
    bdna_value_t* a = bdna_graph_value(g, s2, 2, BDNA_F32, "A");
    bdna_value_t* b = bdna_graph_value(g, s2, 2, BDNA_F32, "B");
    assert(a && b);

    /* Materialize inputs */
    bdna_value_impl_t* av = (bdna_value_impl_t*)a;
    bdna_value_impl_t* bv = (bdna_value_impl_t*)b;
    av->tensor = bdna_tensor_create(s2, 2, BDNA_F32);
    bv->tensor = bdna_tensor_create(s2, 2, BDNA_F32);
    bdna_tensor_fill_f32(av->tensor, 2.0f);
    bdna_tensor_fill_f32(bv->tensor, 3.0f);

    /* Build graph: C = A + B */
    bdna_value_t* c = bdna_graph_add(g, a, b);
    assert(c != NULL);

    /* Execute */
    bdna_status_t st = bdna_graph_compute(g);
    assert(st == BDNA_OK);

    /* Verify */
    bdna_value_impl_t* cv = (bdna_value_impl_t*)c;
    assert(cv->tensor != NULL);
    float* data = (float*)cv->tensor->data;
    for (int i = 0; i < 16; i++) assert(fabsf(data[i] - 5.0f) < 1e-5f);

    bdna_graph_destroy(g);
    printf("Graph IR test PASSED\n");
    bdna_deinit();
    return 0;
}
