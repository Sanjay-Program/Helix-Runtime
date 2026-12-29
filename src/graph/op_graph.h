#ifndef HELIX_OP_GRAPH_H
#define HELIX_OP_GRAPH_H

#include "helix/runtime.h"
#include "../quant/quant_registry.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_GOP_EMBED       = 0,
    HELIX_GOP_RMSNORM     = 1,
    HELIX_GOP_LAYERNORM   = 2,
    HELIX_GOP_MATMUL      = 3,
    HELIX_GOP_ROPE        = 4,
    HELIX_GOP_ATTN_GQA    = 5,
    HELIX_GOP_ATTN_MLA    = 6,
    HELIX_GOP_SILU        = 7,
    HELIX_GOP_GELU        = 8,
    HELIX_GOP_SWIGLU      = 9,
    HELIX_GOP_RESIDUAL    = 10,
    HELIX_GOP_MOE_ROUTE   = 11,
    HELIX_GOP_MOE_EXPERT  = 12,
    HELIX_GOP_SOFTMAX     = 13,
    HELIX_GOP_FUSED_NORM_MM = 14,
    HELIX_GOP_FUSED_RES_NORM = 15,
    HELIX_GOP_FUSED_GATE_UP  = 16
} helix_gop_kind_t;

typedef struct {
    int id;
    helix_gop_kind_t kind;
    int inputs[3];
    int n_inputs;
    int out_m;
    int out_n;
    helix_quant_id_t dtype;
    uint64_t out_bytes;
    int fused_away;
    int buf_slot;      /* assigned reusable intermediate buffer slot */
    char tag[32];
} helix_gop_node_t;

typedef struct {
    size_t node_count;
    size_t active_nodes;
    size_t fused_pairs;
    size_t buf_slots_used;
    uint64_t naive_bytes;
    uint64_t planned_bytes;
} helix_op_graph_stats_t;

typedef struct helix_op_graph helix_op_graph_t;

helix_status_t helix_op_graph_create(helix_op_graph_t** out);
void helix_op_graph_destroy(helix_op_graph_t* g);

int helix_op_graph_add(helix_op_graph_t* g, helix_gop_kind_t kind,
                       const int* inputs, int n_inputs,
                       int out_m, int out_n, helix_quant_id_t dtype,
                       const char* tag);

/* Runs fusion pass (RESIDUAL+RMSNORM, RMSNORM+MATMUL, parallel GATE+UP) and
 * linear-scan buffer-slot reuse planning. */
helix_status_t helix_op_graph_optimize(helix_op_graph_t* g, helix_op_graph_stats_t* out_stats);
const helix_gop_node_t* helix_op_graph_node(const helix_op_graph_t* g, int id);

/* Builds a canonical transformer decoder block graph (dense GQA or MLA/MoE). */
helix_status_t helix_op_graph_build_block(helix_op_graph_t* g, int batch, int hidden,
                                          int inter, int q_dim, int kv_dim,
                                          int is_mla, int is_moe,
                                          helix_quant_id_t weight_q);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_OP_GRAPH_H */
