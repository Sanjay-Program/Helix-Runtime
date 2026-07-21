#include "bdna.h"
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

struct bdna_amp_scaler {
    float scale;
    float growth_factor;
    float backoff_factor;
    int growth_interval;
    int successful_steps;
};

typedef struct bdna_node {
    int dummy;
} bdna_node_t;

typedef struct bdna_value {
    int id;
    int64_t shape[8]; // BDNA_MAX_DIMS
    int ndim;
    bdna_dtype_t dtype;
    bdna_tensor_t* tensor;  /* Materialized data */
    bdna_node_t* producer;  /* Which node produced this value */
    int ref_count;          /* How many nodes consume this */
    char name[64]; // BDNA_MAX_TENSOR_NAME
    bool is_constant;       /* Weight/bias - never changes */
    bdna_tensor_t* grad;    /* Autograd derivative */
} bdna_value_t;

typedef struct bdna_node_impl { int dummy; } bdna_node_impl_t;

typedef struct bdna_graph_impl {
    bdna_allocator_t* arena;
    bdna_node_impl_t* nodes;
    int node_count;
    int node_capacity;
    bdna_value_t* values;
    int value_count;
    int value_capacity;
    bdna_node_impl_t** execution_order;
    int exec_count;
    bool is_built;
} bdna_graph_impl_t;

bdna_amp_scaler_t* bdna_amp_scaler_create(float init_scale, float growth_factor, float backoff_factor, int growth_interval) {
    bdna_amp_scaler_t* scaler = (bdna_amp_scaler_t*)malloc(sizeof(bdna_amp_scaler_t));
    if (!scaler) return NULL;
    scaler->scale = init_scale;
    scaler->growth_factor = growth_factor;
    scaler->backoff_factor = backoff_factor;
    scaler->growth_interval = growth_interval;
    scaler->successful_steps = 0;
    return scaler;
}

void bdna_amp_scaler_destroy(bdna_amp_scaler_t* scaler) {
    if (scaler) free(scaler);
}

void bdna_amp_scaler_scale(bdna_amp_scaler_t* scaler, bdna_tensor_t* loss) {
    if (!scaler || !loss || loss->dtype != BDNA_F32) return;
    
    float* data = (float*)loss->data;
    size_t count = bdna_tensor_nelements(loss);
    for (size_t i = 0; i < count; i++) {
        data[i] *= scaler->scale;
    }
}

// Helper: check if any float in a tensor is Inf or NaN and unscale
static bool check_and_unscale_tensor(bdna_tensor_t* t, float inv_scale) {
    if (!t || t->dtype != BDNA_F32) return false;
    
    float* data = (float*)t->data;
    size_t count = bdna_tensor_nelements(t);
    bool has_inf_nan = false;
    
    for (size_t i = 0; i < count; i++) {
        float val = data[i];
        union { float f; uint32_t u; } u;
        u.f = val;
        if ((u.u & 0x7F800000) == 0x7F800000) {
            has_inf_nan = true;
            break; // Stop immediately on overflow
        }
    }
    
    if (!has_inf_nan) {
        for (size_t i = 0; i < count; i++) {
            data[i] *= inv_scale;
        }
    }
    return has_inf_nan;
}

bool bdna_amp_scaler_step(bdna_amp_scaler_t* scaler, bdna_optimizer_t* opt, bdna_graph_t* g) {
    if (!scaler || !opt || !g) return false;
    
    bdna_graph_impl_t* graph = (bdna_graph_impl_t*)g;
    float inv_scale = 1.0f / scaler->scale;
    bool overflow = false;
    
    // Iterate through all values in the graph and unscale their gradients
    for (int i = 0; i < graph->value_count; i++) {
        bdna_value_t* v = &graph->values[i];
        if (v && v->grad) {
            bool has_overflow = check_and_unscale_tensor(v->grad, inv_scale);
            if (has_overflow) {
                overflow = true;
                break;
            }
        }
    }
    
    if (overflow) {
        // Overflow detected! Backoff the scale and skip optimizer step.
        scaler->scale *= scaler->backoff_factor;
        scaler->successful_steps = 0;
        return false;
    }
    
    // No overflow. Step the optimizer.
    bdna_optim_step(opt, g);
    return true;
}

void bdna_amp_scaler_update(bdna_amp_scaler_t* scaler) {
    if (!scaler) return;
    scaler->successful_steps++;
    if (scaler->successful_steps >= scaler->growth_interval) {
        scaler->scale *= scaler->growth_factor;
        scaler->successful_steps = 0;
    }
}
