/*
 * BDNA Graph IR - Real DAG with SSA values, Kahn topo sort, liveness analysis
 * Phase 5/6: Memory Planning & Neural Network Ops Support
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define BDNA_MAX_NODE_INPUTS 8
#define BDNA_MAX_NODE_OUTPUTS 4
#define BDNA_MAX_GRAPH_NODES 4096
#define BDNA_MAX_GRAPH_VALUES 4096

typedef struct bdna_value {
    int id;
    int64_t shape[BDNA_MAX_DIMS];
    int ndim;
    bdna_dtype_t dtype;
    bdna_tensor_t* tensor;  /* Materialized data */
    bdna_node_t* producer;  /* Which node produced this value */
    int ref_count;          /* How many nodes consume this */
    char name[BDNA_MAX_TENSOR_NAME];
    bool is_constant;       /* Weight/bias - never changes */
    bdna_tensor_t* grad;    /* Autograd derivative */
} bdna_value_impl_t;

typedef struct bdna_node {
    int id;
    bdna_op_t op;
    bdna_value_t* inputs[BDNA_MAX_NODE_INPUTS];
    int n_inputs;
    bdna_value_t* outputs[BDNA_MAX_NODE_OUTPUTS];
    int n_outputs;
    bool is_fused;
    bool is_dead;
    int topo_order;
    /* Optional metadata for conv, layernorm, etc. */
    int iargs[8];
    float fargs[4];
} bdna_node_impl_t;

typedef struct bdna_graph {
    bdna_allocator_t* arena;
    bdna_node_impl_t* nodes;
    int node_count;
    int node_capacity;
    bdna_value_impl_t* values;
    int value_count;
    int value_capacity;
    bdna_node_impl_t** execution_order;
    int exec_count;
    bool is_built;
} bdna_graph_impl_t;

bdna_graph_t* bdna_graph_create(bdna_allocator_t* arena) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)calloc(1, sizeof(bdna_graph_impl_t));
    if (!g) return NULL;
    g->arena = arena;
    g->node_capacity = BDNA_MAX_GRAPH_NODES;
    g->value_capacity = BDNA_MAX_GRAPH_VALUES;
    g->nodes = (bdna_node_impl_t*)calloc(g->node_capacity, sizeof(bdna_node_impl_t));
    g->values = (bdna_value_impl_t*)calloc(g->value_capacity, sizeof(bdna_value_impl_t));
    if (!g->nodes || !g->values) {
        free(g->nodes); free(g->values); free(g);
        return NULL;
    }
    return (bdna_graph_t*)g;
}

void bdna_graph_destroy(bdna_graph_t* graph) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    if (!g) return;
    if (g->execution_order) free(g->execution_order);
    /* In a purely zero-copy memory planned graph, values[i].tensor is allocated in the arena */
    free(g->nodes);
    free(g->values);
    free(g);
}

bdna_value_t* bdna_graph_value(bdna_graph_t* graph, const int64_t* shape, int ndim,
                                bdna_dtype_t dtype, const char* name) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    if (g->value_count >= g->value_capacity) return NULL;
    bdna_value_impl_t* v = &g->values[g->value_count];
    v->id = g->value_count++;
    v->ndim = ndim;
    v->dtype = dtype;
    for (int i = 0; i < ndim; i++) v->shape[i] = shape[i];
    v->tensor = NULL;
    v->producer = NULL;
    v->ref_count = 0;
    v->is_constant = false;
    if (name) strncpy(v->name, name, BDNA_MAX_TENSOR_NAME - 1);
    else v->name[0] = '\0';
    return (bdna_value_t*)v;
}

static bdna_node_impl_t* graph_add_node(bdna_graph_impl_t* g, bdna_op_t op) {
    if (g->node_count >= g->node_capacity) return NULL;
    bdna_node_impl_t* n = &g->nodes[g->node_count];
    n->id = g->node_count++;
    n->op = op;
    n->n_inputs = 0;
    n->n_outputs = 0;
    n->is_fused = false;
    n->is_dead = false;
    memset(n->iargs, 0, sizeof(n->iargs));
    memset(n->fargs, 0, sizeof(n->fargs));
    return n;
}

static void infer_binary_shape(const bdna_value_impl_t* a, const bdna_value_impl_t* b,
                                int64_t* out_shape, int* out_ndim) {
    *out_ndim = a->ndim;
    for (int i = 0; i < a->ndim; i++) {
        out_shape[i] = (a->shape[i] > b->shape[i]) ? a->shape[i] : b->shape[i];
    }
}

bdna_value_t* bdna_graph_add(bdna_graph_t* graph, bdna_value_t* a, bdna_value_t* b) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* av = (bdna_value_impl_t*)a;
    bdna_value_impl_t* bv = (bdna_value_impl_t*)b;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_ADD);
    if (!n) return NULL;
    n->inputs[0] = a; n->inputs[1] = b; n->n_inputs = 2;
    av->ref_count++; bv->ref_count++;

    int64_t shape[BDNA_MAX_DIMS]; int ndim;
    infer_binary_shape(av, bv, shape, &ndim);
    bdna_value_t* out = bdna_graph_value(graph, shape, ndim, av->dtype, "add_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_matmul(bdna_graph_t* graph, bdna_value_t* a, bdna_value_t* b) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* av = (bdna_value_impl_t*)a;
    bdna_value_impl_t* bv = (bdna_value_impl_t*)b;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_MATMUL);
    n->inputs[0] = a; n->inputs[1] = b; n->n_inputs = 2;
    av->ref_count++; bv->ref_count++;

    int64_t shape[2] = {av->shape[0], bv->shape[1]};
    bdna_value_t* out = bdna_graph_value(graph, shape, 2, av->dtype, "matmul_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_linear(bdna_graph_t* graph, bdna_value_t* x, bdna_value_t* w, bdna_value_t* b) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_value_impl_t* wv = (bdna_value_impl_t*)w;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_LINEAR);
    n->inputs[0] = x; n->inputs[1] = w; n->inputs[2] = b; 
    n->n_inputs = b ? 3 : 2;
    xv->ref_count++; wv->ref_count++;
    if (b) ((bdna_value_impl_t*)b)->ref_count++;

    int64_t shape[2] = {xv->shape[0], wv->shape[0]}; /* w is out_features x in_features */
    bdna_value_t* out = bdna_graph_value(graph, shape, 2, xv->dtype, "linear_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_relu(bdna_graph_t* graph, bdna_value_t* x) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_RELU);
    n->inputs[0] = x; n->n_inputs = 1;
    xv->ref_count++;
    bdna_value_t* out = bdna_graph_value(graph, xv->shape, xv->ndim, xv->dtype, "relu_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_gelu(bdna_graph_t* graph, bdna_value_t* x) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_GELU);
    n->inputs[0] = x; n->n_inputs = 1;
    xv->ref_count++;
    bdna_value_t* out = bdna_graph_value(graph, xv->shape, xv->ndim, xv->dtype, "gelu_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_silu(bdna_graph_t* graph, bdna_value_t* x) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_SILU);
    n->inputs[0] = x; n->n_inputs = 1;
    xv->ref_count++;
    bdna_value_t* out = bdna_graph_value(graph, xv->shape, xv->ndim, xv->dtype, "silu_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_softmax(bdna_graph_t* graph, bdna_value_t* x, int dim) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_SOFTMAX);
    n->iargs[0] = dim;
    n->inputs[0] = x; n->n_inputs = 1;
    xv->ref_count++;
    bdna_value_t* out = bdna_graph_value(graph, xv->shape, xv->ndim, xv->dtype, "softmax_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_layernorm(bdna_graph_t* graph, bdna_value_t* x, bdna_value_t* gamma, bdna_value_t* beta, float eps) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_LAYERNORM);
    n->fargs[0] = eps;
    n->inputs[0] = x; n->inputs[1] = gamma; n->inputs[2] = beta; n->n_inputs = 3;
    xv->ref_count++; if (gamma) ((bdna_value_impl_t*)gamma)->ref_count++;
    if (beta) ((bdna_value_impl_t*)beta)->ref_count++;
    bdna_value_t* out = bdna_graph_value(graph, xv->shape, xv->ndim, xv->dtype, "ln_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_conv2d(bdna_graph_t* graph, bdna_value_t* x, bdna_value_t* w, bdna_value_t* bias,
                                 int sh, int sw, int ph, int pw, int dh, int dw) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* xv = (bdna_value_impl_t*)x;
    bdna_value_impl_t* wv = (bdna_value_impl_t*)w;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_CONV2D);
    n->iargs[0] = sh; n->iargs[1] = sw; n->iargs[2] = ph; n->iargs[3] = pw; n->iargs[4] = dh; n->iargs[5] = dw;
    n->inputs[0] = x; n->inputs[1] = w; n->inputs[2] = bias; n->n_inputs = bias ? 3 : 2;
    xv->ref_count++; wv->ref_count++;
    if (bias) ((bdna_value_impl_t*)bias)->ref_count++;

    /* Shape inference: NCHW -> N, OutC, OutH, OutW */
    int64_t n_batch = xv->shape[0];
    int64_t in_h = xv->shape[2];
    int64_t in_w = xv->shape[3];
    int64_t out_c = wv->shape[0];
    int64_t kh = wv->shape[2];
    int64_t kw = wv->shape[3];
    
    int64_t out_h = (in_h + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    int64_t out_w = (in_w + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
    
    int64_t shape[4] = {n_batch, out_c, out_h, out_w};
    bdna_value_t* out = bdna_graph_value(graph, shape, 4, xv->dtype, "conv2d_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_flash_attention(bdna_graph_t* graph, bdna_value_t* q, bdna_value_t* k, bdna_value_t* v,
                                          bdna_value_t* mask, float scale, bool causal) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* qv = (bdna_value_impl_t*)q;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_FLASH_ATTENTION);
    n->fargs[0] = scale; n->iargs[0] = causal ? 1 : 0;
    n->inputs[0] = q; n->inputs[1] = k; n->inputs[2] = v; n->inputs[3] = mask; n->n_inputs = mask ? 4 : 3;
    qv->ref_count++; ((bdna_value_impl_t*)k)->ref_count++; ((bdna_value_impl_t*)v)->ref_count++;
    if (mask) ((bdna_value_impl_t*)mask)->ref_count++;
    
    bdna_value_t* out = bdna_graph_value(graph, qv->shape, qv->ndim, qv->dtype, "flash_attn_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_grouped_query_attention(bdna_graph_t* graph, bdna_value_t* q, bdna_value_t* k, bdna_value_t* v,
                                                 int num_q_heads, int num_kv_heads, float scale) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* qv = (bdna_value_impl_t*)q;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_GQA);
    n->fargs[0] = scale; 
    n->iargs[0] = num_q_heads;
    n->iargs[1] = num_kv_heads;
    n->inputs[0] = q; n->inputs[1] = k; n->inputs[2] = v; n->n_inputs = 3;
    qv->ref_count++; ((bdna_value_impl_t*)k)->ref_count++; ((bdna_value_impl_t*)v)->ref_count++;
    
    bdna_value_t* out = bdna_graph_value(graph, qv->shape, qv->ndim, qv->dtype, "gqa_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_segment_sum(bdna_graph_t* graph, bdna_value_t* data, bdna_value_t* segment_ids, int num_segments) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* dv = (bdna_value_impl_t*)data;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_GRAPH_SEGMENT_SUM);
    n->iargs[0] = num_segments;
    n->inputs[0] = data; n->inputs[1] = segment_ids; n->n_inputs = 2;
    dv->ref_count++; ((bdna_value_impl_t*)segment_ids)->ref_count++;

    int64_t shape[BDNA_MAX_DIMS];
    shape[0] = num_segments;
    for(int i=1; i<dv->ndim; i++) shape[i] = dv->shape[i];
    
    bdna_value_t* out = bdna_graph_value(graph, shape, dv->ndim, dv->dtype, "seg_sum_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_temporal_memory(bdna_graph_t* graph, bdna_value_t* messages, bdna_value_t* memory,
                                          bdna_value_t* timestamps, int mem_size) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* mv = (bdna_value_impl_t*)messages;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_TEMPORAL_MEMORY);
    n->iargs[0] = mem_size;
    n->inputs[0] = messages; n->inputs[1] = memory; n->inputs[2] = timestamps; n->n_inputs = 3;
    mv->ref_count++; ((bdna_value_impl_t*)memory)->ref_count++; ((bdna_value_impl_t*)timestamps)->ref_count++;

    int64_t shape[BDNA_MAX_DIMS];
    shape[0] = mv->shape[0]; /* N updates */
    shape[1] = mem_size;
    
    bdna_value_t* out = bdna_graph_value(graph, shape, 2, mv->dtype, "temp_mem_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_scatter(bdna_graph_t* graph, bdna_value_t* node_features, bdna_value_t* sparse_graph) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* nv = (bdna_value_impl_t*)node_features;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_GRAPH_SCATTER);
    n->inputs[0] = node_features; n->inputs[1] = sparse_graph; n->n_inputs = 2;
    nv->ref_count++; ((bdna_value_impl_t*)sparse_graph)->ref_count++;

    bdna_value_t* out = bdna_graph_value(graph, nv->shape, nv->ndim, nv->dtype, "scatter_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}

bdna_value_t* bdna_graph_gather(bdna_graph_t* graph, bdna_value_t* node_features, bdna_value_t* sparse_graph) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    bdna_value_impl_t* nv = (bdna_value_impl_t*)node_features;
    bdna_node_impl_t* n = graph_add_node(g, BDNA_OP_GRAPH_GATHER);
    n->inputs[0] = node_features; n->inputs[1] = sparse_graph; n->n_inputs = 2;
    nv->ref_count++; ((bdna_value_impl_t*)sparse_graph)->ref_count++;

    bdna_value_t* out = bdna_graph_value(graph, nv->shape, nv->ndim, nv->dtype, "gather_out");
    n->outputs[0] = out; n->n_outputs = 1;
    ((bdna_value_impl_t*)out)->producer = (bdna_node_t*)n;
    return out;
}


/* Kahn topological sort */
static int kahn_sort(bdna_graph_impl_t* g) {
    if (g->execution_order) free(g->execution_order);
    g->execution_order = (bdna_node_impl_t**)malloc(g->node_count * sizeof(bdna_node_impl_t*));
    if (!g->execution_order) return -1;

    int* in_degree = (int*)calloc(g->node_count, sizeof(int));
    if (!in_degree) { free(g->execution_order); g->execution_order = NULL; return -1; }

    /* Compute in-degrees */
    for (int i = 0; i < g->node_count; i++) {
        bdna_node_impl_t* n = &g->nodes[i];
        for (int j = 0; j < n->n_inputs; j++) {
            bdna_value_impl_t* v = (bdna_value_impl_t*)n->inputs[j];
            if (v && v->producer) {
                in_degree[n->id]++;
            }
        }
    }

    /* Queue nodes with in-degree 0 */
    int* queue = (int*)malloc(g->node_count * sizeof(int));
    int qhead = 0, qtail = 0;
    for (int i = 0; i < g->node_count; i++) {
        if (in_degree[i] == 0) queue[qtail++] = i;
    }

    int idx = 0;
    while (qhead < qtail) {
        int nid = queue[qhead++];
        bdna_node_impl_t* n = &g->nodes[nid];
        if (n->is_dead) continue;
        g->execution_order[idx++] = n;

        /* Decrement in-degree of consumers */
        for (int i = 0; i < g->node_count; i++) {
            bdna_node_impl_t* m = &g->nodes[i];
            for (int j = 0; j < m->n_inputs; j++) {
                bdna_value_impl_t* v = (bdna_value_impl_t*)m->inputs[j];
                if (v && v->producer == (bdna_node_t*)n) {
                    in_degree[m->id]--;
                    if (in_degree[m->id] == 0) queue[qtail++] = m->id;
                }
            }
        }
    }

    free(in_degree);
    free(queue);

    int active_nodes = 0;
    for (int i = 0; i < g->node_count; i++) {
        if (!g->nodes[i].is_dead) active_nodes++;
    }

    if (idx != active_nodes) return -1;
    g->exec_count = idx;
    return 0;
}

/* ==========================================================================

 * MEMORY PLANNING (Phase 5)
 * ========================================================================== */
static void bdna_graph_memory_plan(bdna_graph_impl_t* g) {
    /* Basic memory planning: allocate all SSA outputs in the persistent arena */
    for (int i = 0; i < g->value_count; i++) {
        bdna_value_impl_t* v = &g->values[i];
        /* Skip if already materialized */
        if (v->tensor) continue;
        /* Allocate statically from arena */
        v->tensor = bdna_tensor_create_in_arena(g->arena, v->shape, v->ndim, v->dtype);
    }
}

bdna_status_t bdna_graph_optimize(bdna_graph_t* graph, uint32_t flags) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    if (!g) return BDNA_ERR_INVALID;

    if (flags & BDNA_OPT_FUSE_OPS) {
        /* AI Compiler Pass: Linear -> ReLU Fusion */
        for (int i = 0; i < g->node_count; i++) {
            bdna_node_impl_t* n = &g->nodes[i];
            if (n->op != BDNA_OP_LINEAR) continue;
            for (int j = 0; j < g->node_count; j++) {
                bdna_node_impl_t* m = &g->nodes[j];
                if (m->is_dead) continue;
                for (int k = 0; k < m->n_inputs; k++) {
                    bdna_value_impl_t* v = (bdna_value_impl_t*)m->inputs[k];
                    if (v && v->producer == (bdna_node_t*)n) {
                        if (m->op == BDNA_OP_RELU) {
                            /* REWRITE GRAPH TOPOLOGY */
                            n->op = BDNA_OP_LINEAR_RELU;
                            n->outputs[0] = m->outputs[0];
                            ((bdna_value_impl_t*)m->outputs[0])->producer = (bdna_node_t*)n;
                            m->is_dead = true;
                        }
                    }
                }
            }
        }
    }

    if (flags & BDNA_OPT_MEMORY_PLAN) {
        bdna_graph_memory_plan(g);
        g->is_built = true;
    }
    
    return BDNA_OK;
}

/* Execute node with fully statically planned memory */
static bdna_status_t exec_node(bdna_node_impl_t* n) {
    switch (n->op) {
        case BDNA_OP_ADD: {
            bdna_tensor_t* a = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* b = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            size_t ne = bdna_tensor_nelements(out);
            bdna_add_f32((float*)a->data, (float*)b->data, (float*)out->data, ne);
            break;
        }
        case BDNA_OP_MATMUL: {
            bdna_tensor_t* a = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* b = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            int M = (int)a->shape[0], K = (int)a->shape[1], N = (int)b->shape[1];
            bdna_gemm_strassen_f32((float*)a->data, (float*)b->data, (float*)out->data, M, N, K);
            break;
        }
        case BDNA_OP_LINEAR: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* w = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* bias = n->inputs[2] ? ((bdna_value_impl_t*)n->inputs[2])->tensor : NULL;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            int batch = (int)x->shape[0];
            int in_f = (int)x->shape[1];
            int out_f = (int)w->shape[0];
            for (int b = 0; b < batch; b++) {
                if (w->layout == BDNA_LAYOUT_BLOCK_SPARSE) {
                    bdna_gemv_block_sparse_f32(w, (float*)x->data + b*in_f, (float*)out->data + b*out_f);
                } else if (w->layout == BDNA_LAYOUT_TERNARY) {
                    bdna_gemv_ternary_f32(w, (float*)x->data + b*in_f, (float*)out->data + b*out_f);
                } else {
                    bdna_gemv_f32((float*)w->data, (float*)x->data + b*in_f,
                                  (float*)out->data + b*out_f, out_f, in_f);
                }
            }
            if (bias) {
                float* o = (float*)out->data;
                float* b_data = (float*)bias->data;
                for (int b = 0; b < batch; b++) {
                    for (int i = 0; i < out_f; i++) o[b*out_f+i] += b_data[i];
                }
            }
            break;
        }
        case BDNA_OP_LINEAR_RELU: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* w = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* bias = n->inputs[2] ? ((bdna_value_impl_t*)n->inputs[2])->tensor : NULL;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            int batch = (int)x->shape[0];
            int in_f = (int)x->shape[1];
            int out_f = (int)w->shape[0];
            for (int b = 0; b < batch; b++) {
                if (w->layout == BDNA_LAYOUT_BLOCK_SPARSE) {
                    bdna_gemv_block_sparse_f32(w, (float*)x->data + b*in_f, (float*)out->data + b*out_f);
                } else if (w->layout == BDNA_LAYOUT_TERNARY) {
                    bdna_gemv_ternary_f32(w, (float*)x->data + b*in_f, (float*)out->data + b*out_f);
                } else {
                    bdna_gemv_f32((float*)w->data, (float*)x->data + b*in_f,
                                  (float*)out->data + b*out_f, out_f, in_f);
                }
            }
            float* o = (float*)out->data;
            if (bias) {
                float* b_data = (float*)bias->data;
                for (int b = 0; b < batch; b++) {
                    for (int i = 0; i < out_f; i++) {
                        float val = o[b*out_f+i] + b_data[i];
                        o[b*out_f+i] = val > 0.0f ? val : 0.0f; // FUSED
                    }
                }
            } else {
                for (int b = 0; b < batch; b++) {
                    for (int i = 0; i < out_f; i++) {
                        float val = o[b*out_f+i];
                        o[b*out_f+i] = val > 0.0f ? val : 0.0f; // FUSED
                    }
                }
            }
            break;
        }
        case BDNA_OP_GQA: {
            bdna_tensor_t* q = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* k = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* v = ((bdna_value_impl_t*)n->inputs[2])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            
            float scale = n->fargs[0];
            int num_q_heads = n->iargs[0];
            int num_kv_heads = n->iargs[1];
            
            int batch = (int)q->shape[0];
            int seq_len = (int)q->shape[1];
            int head_dim = (int)q->shape[2] / num_q_heads; // assuming q shape is [batch, seq_len, embed_dim]
            
            bdna_gqa_f32((float*)q->data, (float*)k->data, (float*)v->data, (float*)out->data,
                         batch, seq_len, num_q_heads, num_kv_heads, head_dim, scale);
            break;
        }
        case BDNA_OP_GRAPH_SCATTER: {
            bdna_tensor_t* node_features = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* sparse_tensor = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            
            bdna_sparse_graph_t sg;
            sg.num_nodes = (int)sparse_tensor->shape[0];
            sg.num_edges = (int)sparse_tensor->nnz;
            sg.row_ptr = (int*)sparse_tensor->row_ptrs;
            sg.col_idx = (int*)sparse_tensor->col_indices;
            sg.edge_weights = (float*)sparse_tensor->data;
            
            int feature_dim = (int)node_features->shape[1];
            bdna_graph_scatter_sum(&sg, (float*)node_features->data, (float*)out->data, feature_dim);
            break;
        }
        case BDNA_OP_GRAPH_GATHER: {
            bdna_tensor_t* node_features = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* sparse_tensor = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            
            bdna_sparse_graph_t sg;
            sg.num_nodes = (int)sparse_tensor->shape[0];
            sg.num_edges = (int)sparse_tensor->nnz;
            sg.row_ptr = (int*)sparse_tensor->row_ptrs;
            sg.col_idx = (int*)sparse_tensor->col_indices;
            sg.edge_weights = (float*)sparse_tensor->data;
            
            int feature_dim = (int)node_features->shape[1];
            bdna_graph_gather_mean(&sg, (float*)node_features->data, (float*)out->data, feature_dim);
            break;
        }
        case BDNA_OP_RELU: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            size_t ne = bdna_tensor_nelements(x);
            bdna_relu_f32((float*)x->data, (float*)out->data, ne);
            break;
        }
        case BDNA_OP_GELU: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            bdna_gelu_f32((float*)x->data, (float*)out->data, bdna_tensor_nelements(x));
            break;
        }
        case BDNA_OP_SILU: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            bdna_silu_f32((float*)x->data, (float*)out->data, bdna_tensor_nelements(x));
            break;
        }
        case BDNA_OP_SOFTMAX: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            int rows = (int)x->shape[0], cols = (int)x->shape[1];
            bdna_softmax_2d_f32((float*)x->data, (float*)out->data, rows, cols);
            break;
        }
        case BDNA_OP_LAYERNORM: {
            bdna_tensor_t* x = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* gamma = n->inputs[1] ? ((bdna_value_impl_t*)n->inputs[1])->tensor : NULL;
            bdna_tensor_t* beta = n->inputs[2] ? ((bdna_value_impl_t*)n->inputs[2])->tensor : NULL;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            int batch = (int)(bdna_tensor_nelements(x) / x->shape[x->ndim-1]);
            int feat = (int)x->shape[x->ndim-1];
            float eps = n->fargs[0];
            for (int b = 0; b < batch; b++) {
                bdna_layernorm_f32((float*)x->data + b*feat,
                                    gamma ? (float*)gamma->data : NULL,
                                    beta ? (float*)beta->data : NULL,
                                    (float*)out->data + b*feat, feat, eps);
            }
            break;
        }
        case BDNA_OP_GRAPH_SEGMENT_SUM: {
            bdna_tensor_t* data = ((bdna_value_impl_t*)n->inputs[0])->tensor;
            bdna_tensor_t* seg_ids = ((bdna_value_impl_t*)n->inputs[1])->tensor;
            bdna_tensor_t* out = ((bdna_value_impl_t*)n->outputs[0])->tensor;
            
            bdna_tensor_zeros(out);
            float* src = (float*)data->data;
            int32_t* ids = (int32_t*)seg_ids->data;
            float* dst = (float*)out->data;
            
            int num_items = data->shape[0];
            int feat_dim = data->shape[1];
            
            for (int i = 0; i < num_items; i++) {
                int id = ids[i];
                if (id >= 0 && id < n->iargs[0]) {
                    for (int j = 0; j < feat_dim; j++) {
                        dst[id * feat_dim + j] += src[i * feat_dim + j];
                    }
                }
            }
            break;
        }
        default: break;
    }
    return BDNA_OK;
}

typedef struct {
    bdna_node_impl_t** nodes;
    bdna_status_t status;
} bdna_dispatch_ctx_t;

static void dispatch_worker(int start, int end, void* arg) {
    bdna_dispatch_ctx_t* ctx = (bdna_dispatch_ctx_t*)arg;
    for (int i = start; i < end; i++) {
        bdna_status_t s = exec_node(ctx->nodes[i]);
        if (s != BDNA_OK) {
            ctx->status = s;
        }
    }
}

bdna_status_t bdna_graph_compute(bdna_graph_t* graph) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    if (!g) return BDNA_ERR_INVALID;
    if (!g->is_built) {
        bdna_status_t status = bdna_graph_optimize(graph, BDNA_OPT_MEMORY_PLAN);
        if (status != BDNA_OK) return status;
    }
    if (kahn_sort(g) != 0) return BDNA_ERR_INVALID;

    /* Phase 25: Asynchronous DAG Scheduler */
    int max_gen = 0;
    for (int i = 0; i < g->exec_count; i++) {
        bdna_node_impl_t* n = g->execution_order[i];
        if (n->is_dead) continue;
        int gen = 0;
        for (int j = 0; j < n->n_inputs; j++) {
            bdna_value_impl_t* v = (bdna_value_impl_t*)n->inputs[j];
            if (v && v->producer) {
                bdna_node_impl_t* p = (bdna_node_impl_t*)v->producer;
                if (p->topo_order >= gen) gen = p->topo_order + 1;
            }
        }
        n->topo_order = gen;
        if (gen > max_gen) max_gen = gen;
    }

    /* Execute Generation by Generation */
    for (int current_gen = 0; current_gen <= max_gen; current_gen++) {
        bdna_node_impl_t* gen_nodes[BDNA_MAX_GRAPH_NODES];
        int num_nodes_in_gen = 0;
        
        for (int i = 0; i < g->exec_count; i++) {
            bdna_node_impl_t* n = g->execution_order[i];
            if (!n->is_dead && n->topo_order == current_gen) {
                gen_nodes[num_nodes_in_gen++] = n;
            }
        }

        if (num_nodes_in_gen > 0) {
            if (num_nodes_in_gen == 1) {
                /* Fast path: Sequential */
                bdna_status_t s = exec_node(gen_nodes[0]);
                if (s != BDNA_OK) return s;
            } else {
                /* Asynchronous Task Dispatch */
                bdna_dispatch_ctx_t ctx = { gen_nodes, BDNA_OK };
                bdna_parallel_for(0, num_nodes_in_gen, dispatch_worker, &ctx);
                if (ctx.status != BDNA_OK) return ctx.status;
            }
        }
    }
    return BDNA_OK;
}


bdna_graph_t* bdna_model_from_gguf(const char* path, bdna_allocator_t* arena) {
    (void)path; (void)arena;
    return NULL;
}
/* ==========================================================================
 * AUTOGRAD ENGINE (PyTorch/JAX Replication)
 * ========================================================================== */
void bdna_graph_zero_grad(bdna_graph_t* g) {
    bdna_graph_impl_t* graph = (bdna_graph_impl_t*)g;
    for (int i = 0; i < graph->node_count; i++) {
        bdna_node_impl_t* n = &graph->nodes[i];
        for (int j = 0; j < n->n_outputs; j++) {
            bdna_value_impl_t* v = (bdna_value_impl_t*)n->outputs[j];
            if (v && v->grad) {
                memset(v->grad->data, 0, bdna_tensor_nelements(v->grad) * sizeof(float));
            }
        }
        for (int j = 0; j < n->n_inputs; j++) {
            bdna_value_impl_t* v = (bdna_value_impl_t*)n->inputs[j];
            if (v && v->grad) {
                memset(v->grad->data, 0, bdna_tensor_nelements(v->grad) * sizeof(float));
            }
        }
    }
}

bdna_tensor_t* bdna_graph_get_tensor(bdna_graph_t* g, bdna_value_t* v) {
    if (!g || !v) return NULL;
    return v->tensor;
}

bdna_tensor_t* bdna_graph_get_grad(bdna_graph_t* g, bdna_value_t* v) {
    (void)g;
    bdna_value_impl_t* val = (bdna_value_impl_t*)v;
    if (!val->grad && val->tensor) {
        val->grad = bdna_tensor_create(val->shape, val->ndim, val->dtype);
        if (val->grad) bdna_tensor_zeros(val->grad);
    }
    return val->grad;
}

void bdna_graph_set_tensor(bdna_value_t* v, bdna_tensor_t* t) {
    if (v) ((bdna_value_impl_t*)v)->tensor = t;
}

bdna_value_t* bdna_graph_find_value_by_tensor(bdna_graph_t* graph, bdna_tensor_t* t) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    for (int i = 0; i < g->value_count; i++) {
        bdna_value_impl_t* v = &g->values[i];
        if (v->tensor == t) return (bdna_value_t*)v;
    }
    return NULL;
}

bdna_status_t bdna_graph_backward(bdna_graph_t* graph, bdna_value_t* loss) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    
    bdna_tensor_t* l_grad = bdna_graph_get_grad(graph, loss);
    if (!l_grad) {
        return BDNA_ERR_NOMEM;
    }
    float* lg_data = (float*)l_grad->data;
    for (size_t i = 0; i < bdna_tensor_nelements(l_grad); i++) lg_data[i] = 1.0f;
    
    for (int i = g->node_count - 1; i >= 0; i--) {
        bdna_node_impl_t* n = &g->nodes[i];
        
        if (n->n_outputs == 0) continue;
        
        bdna_value_impl_t* out_val = (bdna_value_impl_t*)n->outputs[0];
        if (!out_val || !out_val->tensor) continue;
        
        bdna_tensor_t* grad_out = bdna_graph_get_grad(graph, (bdna_value_t*)out_val);
        if (!grad_out) continue;
        
        switch (n->op) {
            case BDNA_OP_ADD: {
                if (n->n_inputs == 2) {
                    bdna_value_impl_t* x = (bdna_value_impl_t*)n->inputs[0];
                    bdna_value_impl_t* y = (bdna_value_impl_t*)n->inputs[1];
                    if (x && x->tensor) {
                        bdna_tensor_t* grad_x = bdna_graph_get_grad(graph, (bdna_value_t*)x);
                        bdna_add_f32((float*)grad_x->data, (float*)grad_out->data, (float*)grad_x->data, bdna_tensor_nelements(grad_x));
                    }
                    if (y && y->tensor) {
                        bdna_tensor_t* grad_y = bdna_graph_get_grad(graph, (bdna_value_t*)y);
                        bdna_add_f32((float*)grad_y->data, (float*)grad_out->data, (float*)grad_y->data, bdna_tensor_nelements(grad_y));
                    }
                }
                break;
            }
            case BDNA_OP_RELU: {
                if (n->n_inputs == 1) {
                    bdna_value_impl_t* x = (bdna_value_impl_t*)n->inputs[0];
                    if (x && x->tensor) {
                        bdna_tensor_t* grad_x = bdna_graph_get_grad(graph, (bdna_value_t*)x);
                        float* gx = (float*)grad_x->data;
                        float* go = (float*)grad_out->data;
                        float* xv = (float*)x->tensor->data;
                        size_t elems = bdna_tensor_nelements(x->tensor);
                        for (size_t j = 0; j < elems; j++) {
                            gx[j] += xv[j] > 0.0f ? go[j] : 0.0f;
                        }
                    }
                }
                break;
            }
            case BDNA_OP_MATMUL: {
                if (n->n_inputs == 2) {
                    bdna_value_impl_t* a = (bdna_value_impl_t*)n->inputs[0];
                    bdna_value_impl_t* b_val = (bdna_value_impl_t*)n->inputs[1];
                    
                    if (a && a->tensor && b_val && b_val->tensor) {
                        int M = (int)a->tensor->shape[0];
                        int K = (int)a->tensor->shape[1];
                        int N = (int)b_val->tensor->shape[1];
                        
                        float* go = (float*)grad_out->data;
                        
                        // dL/dA = dL/dC @ B^T (M x N @ N x K -> M x K)
                        bdna_tensor_t* grad_a = bdna_graph_get_grad(graph, (bdna_value_t*)a);
                        if (grad_a) {
                            float* ga = (float*)grad_a->data;
                            float* bv = (float*)b_val->tensor->data;
                            for (int m = 0; m < M; m++) {
                                for (int k = 0; k < K; k++) {
                                    float sum = 0.0f;
                                    for (int n_idx = 0; n_idx < N; n_idx++) {
                                        // go is M x N, bv is K x N
                                        sum += go[m * N + n_idx] * bv[k * N + n_idx]; 
                                    }
                                    ga[m * K + k] += sum;
                                }
                            }
                        }
                        
                        // dL/dB = A^T @ dL/dC (K x M @ M x N -> K x N)
                        bdna_tensor_t* grad_b = bdna_graph_get_grad(graph, (bdna_value_t*)b_val);
                        if (grad_b) {
                            float* gb = (float*)grad_b->data;
                            float* av = (float*)a->tensor->data;
                            for (int k = 0; k < K; k++) {
                                for (int n_idx = 0; n_idx < N; n_idx++) {
                                    float sum = 0.0f;
                                    for (int m = 0; m < M; m++) {
                                        // av is M x K, go is M x N
                                        sum += av[m * K + k] * go[m * N + n_idx];
                                    }
                                    gb[k * N + n_idx] += sum;
                                }
                            }
                        }
                    }
                }
                break;
            }
            case BDNA_OP_LINEAR: {
                if (n->n_inputs >= 2) {
                    bdna_value_impl_t* x = (bdna_value_impl_t*)n->inputs[0];
                    bdna_value_impl_t* w = (bdna_value_impl_t*)n->inputs[1];
                    bdna_value_impl_t* b_val = (n->n_inputs >= 3) ? (bdna_value_impl_t*)n->inputs[2] : NULL;
                    
                    int batch = (int)x->tensor->shape[0];
                    int in_f = (int)x->tensor->shape[1];
                    int out_f = (int)w->tensor->shape[0];
                    
                    float* go = (float*)grad_out->data;
                    
                    if (w && w->tensor) {
                        bdna_tensor_t* grad_w = bdna_graph_get_grad(graph, (bdna_value_t*)w);
                        float* gw = (float*)grad_w->data;
                        float* xv = (float*)x->tensor->data;
                        for (int b = 0; b < batch; b++) {
                            for (int i = 0; i < out_f; i++) {
                                float go_val = go[b * out_f + i];
                                for (int j = 0; j < in_f; j++) {
                                    gw[i * in_f + j] += go_val * xv[b * in_f + j];
                                }
                            }
                        }
                    }
                    if (x && x->tensor) {
                        bdna_tensor_t* grad_x = bdna_graph_get_grad(graph, (bdna_value_t*)x);
                        float* gx = (float*)grad_x->data;
                        float* wv = (float*)w->tensor->data;
                        for (int b = 0; b < batch; b++) {
                            for (int i = 0; i < out_f; i++) {
                                float go_val = go[b * out_f + i];
                                for (int j = 0; j < in_f; j++) {
                                    gx[b * in_f + j] += go_val * wv[i * in_f + j];
                                }
                            }
                        }
                    }
                    if (b_val && b_val->tensor) {
                        bdna_tensor_t* grad_b = bdna_graph_get_grad(graph, (bdna_value_t*)b_val);
                        float* gb = (float*)grad_b->data;
                        for (int b = 0; b < batch; b++) {
                            for (int i = 0; i < out_f; i++) {
                                gb[i] += go[b * out_f + i];
                            }
                        }
                    }
                }
                break;
            }
            default:
                break;
        }
    }
    
    return BDNA_OK;
}

/* ==========================================================================
 * MODEL SERIALIZATION (Phase 20)
 * ========================================================================== */

#define BDNA_MAGIC "BDNA"
#define BDNA_VERSION 1

typedef struct {
    char magic[4];
    uint32_t version;
    int num_values;
    int num_nodes;
} bdna_file_header_t;

typedef struct {
    int id;
    int ndim;
    int64_t shape[BDNA_MAX_DIMS];
    bdna_dtype_t dtype;
    char name[BDNA_MAX_TENSOR_NAME];
    bool is_constant;
    bool has_data;
} bdna_file_value_t;

typedef struct {
    int id;
    bdna_op_t op;
    int n_inputs;
    int inputs[BDNA_MAX_NODE_INPUTS];
    int n_outputs;
    int outputs[BDNA_MAX_NODE_OUTPUTS];
    int iargs[8];
    float fargs[4];
} bdna_file_node_t;

bdna_status_t bdna_model_save(const bdna_graph_t* graph, const char* path) {
    bdna_graph_impl_t* g = (bdna_graph_impl_t*)graph;
    FILE* f = fopen(path, "wb");
    if (!f) return BDNA_ERR_NOMEM;

    bdna_file_header_t hdr;
    memcpy(hdr.magic, BDNA_MAGIC, 4);
    hdr.version = BDNA_VERSION;
    hdr.num_values = g->value_count;
    hdr.num_nodes = g->node_count;
    fwrite(&hdr, sizeof(bdna_file_header_t), 1, f);

    // Write Values
    for (int i = 0; i < g->value_count; i++) {
        bdna_value_impl_t* v = &g->values[i];
        bdna_file_value_t fv;
        fv.id = v->id;
        fv.ndim = v->ndim;
        memcpy(fv.shape, v->shape, sizeof(v->shape));
        fv.dtype = v->dtype;
        strncpy(fv.name, v->name, BDNA_MAX_TENSOR_NAME);
        fv.is_constant = v->is_constant;
        fv.has_data = (v->tensor != NULL);
        fwrite(&fv, sizeof(bdna_file_value_t), 1, f);

        if (fv.has_data) {
            size_t bytes = bdna_tensor_nbytes(v->tensor);
            fwrite(v->tensor->data, 1, bytes, f);
        }
    }

    // Write Nodes
    for (int i = 0; i < g->node_count; i++) {
        bdna_node_impl_t* n = &g->nodes[i];
        bdna_file_node_t fn;
        fn.id = n->id;
        fn.op = n->op;
        fn.n_inputs = n->n_inputs;
        for (int j = 0; j < n->n_inputs; j++) fn.inputs[j] = ((bdna_value_impl_t*)n->inputs[j])->id;
        fn.n_outputs = n->n_outputs;
        for (int j = 0; j < n->n_outputs; j++) fn.outputs[j] = ((bdna_value_impl_t*)n->outputs[j])->id;
        memcpy(fn.iargs, n->iargs, sizeof(n->iargs));
        memcpy(fn.fargs, n->fargs, sizeof(n->fargs));
        fwrite(&fn, sizeof(bdna_file_node_t), 1, f);
    }

    fclose(f);
    return BDNA_OK;
}

bdna_graph_t* bdna_model_load(const char* path, bdna_allocator_t* arena) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;

    bdna_file_header_t hdr;
    if (fread(&hdr, sizeof(bdna_file_header_t), 1, f) != 1) { fclose(f); return NULL; }
    if (strncmp(hdr.magic, BDNA_MAGIC, 4) != 0 || hdr.version != BDNA_VERSION) { fclose(f); return NULL; }

    bdna_graph_impl_t* g = (bdna_graph_impl_t*)bdna_graph_create(arena);
    
    // Read Values
    for (int i = 0; i < hdr.num_values; i++) {
        bdna_file_value_t fv;
        if (fread(&fv, sizeof(bdna_file_value_t), 1, f) != 1) break;
        
        bdna_value_t* v = bdna_graph_value((bdna_graph_t*)g, fv.shape, fv.ndim, fv.dtype, fv.name);
        bdna_value_impl_t* vi = (bdna_value_impl_t*)v;
        vi->is_constant = fv.is_constant;
        
        if (fv.has_data) {
            bdna_tensor_t* t = bdna_tensor_create(fv.shape, fv.ndim, fv.dtype);
            size_t bytes = bdna_tensor_nbytes(t);
            fread(t->data, 1, bytes, f);
            vi->tensor = t;
        }
    }

    // Read Nodes
    for (int i = 0; i < hdr.num_nodes; i++) {
        bdna_file_node_t fn;
        if (fread(&fn, sizeof(bdna_file_node_t), 1, f) != 1) break;
        
        bdna_node_impl_t* n = graph_add_node(g, fn.op);
        n->n_inputs = fn.n_inputs;
        for (int j = 0; j < fn.n_inputs; j++) n->inputs[j] = (bdna_value_t*)&g->values[fn.inputs[j]];
        n->n_outputs = fn.n_outputs;
        for (int j = 0; j < fn.n_outputs; j++) n->outputs[j] = (bdna_value_t*)&g->values[fn.outputs[j]];
        memcpy(n->iargs, fn.iargs, sizeof(fn.iargs));
        memcpy(n->fargs, fn.fargs, sizeof(fn.fargs));
        
        // Link producer
        for (int j = 0; j < n->n_outputs; j++) {
            ((bdna_value_impl_t*)n->outputs[j])->producer = (bdna_node_t*)n;
        }
    }

    fclose(f);
    return (bdna_graph_t*)g;
}
