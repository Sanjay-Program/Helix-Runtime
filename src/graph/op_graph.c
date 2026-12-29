#include "op_graph.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HELIX_OPG_MAX_NODES 2048

struct helix_op_graph {
    helix_gop_node_t* nodes;
    size_t n_nodes;
    size_t cap;
};

static uint64_t tensor_bytes(int m, int n, helix_quant_id_t dt) {
    if (m <= 0 || n <= 0) return 0;
    uint64_t rb = 0;
    if (helix_quant_row_bytes(dt, (uint64_t)n, &rb) == HELIX_OK) return (uint64_t)m * rb;
    return (uint64_t)m * (uint64_t)n * 4ULL; /* activation fallback F32 */
}

helix_status_t helix_op_graph_create(helix_op_graph_t** out) {
    if (!out) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_op_graph_t* g = (helix_op_graph_t*)calloc(1, sizeof(*g));
    if (!g) return HELIX_ERR_NOMEM;
    g->cap = 128;
    g->nodes = (helix_gop_node_t*)calloc(g->cap, sizeof(*g->nodes));
    if (!g->nodes) { free(g); return HELIX_ERR_NOMEM; }
    *out = g;
    return HELIX_OK;
}

void helix_op_graph_destroy(helix_op_graph_t* g) {
    if (!g) return;
    free(g->nodes);
    free(g);
}

int helix_op_graph_add(helix_op_graph_t* g, helix_gop_kind_t kind,
                       const int* inputs, int n_inputs,
                       int out_m, int out_n, helix_quant_id_t dtype,
                       const char* tag) {
    if (!g || g->n_nodes >= HELIX_OPG_MAX_NODES || n_inputs < 0 || n_inputs > 3) return -1;
    if (g->n_nodes == g->cap) {
        size_t nc = g->cap * 2;
        helix_gop_node_t* nn = (helix_gop_node_t*)realloc(g->nodes, nc * sizeof(*nn));
        if (!nn) return -1;
        g->nodes = nn;
        g->cap = nc;
    }
    int id = (int)g->n_nodes++;
    helix_gop_node_t* nd = &g->nodes[id];
    memset(nd, 0, sizeof(*nd));
    nd->id = id;
    nd->kind = kind;
    nd->n_inputs = n_inputs;
    for (int i = 0; i < n_inputs; i++) nd->inputs[i] = inputs[i];
    nd->out_m = out_m;
    nd->out_n = out_n;
    nd->dtype = dtype;
    nd->out_bytes = tensor_bytes(out_m, out_n, HELIX_QT_F32);
    nd->buf_slot = -1;
    if (tag) snprintf(nd->tag, sizeof(nd->tag), "%s", tag);
    return id;
}

const helix_gop_node_t* helix_op_graph_node(const helix_op_graph_t* g, int id) {
    if (!g || id < 0 || (size_t)id >= g->n_nodes) return NULL;
    return &g->nodes[id];
}

helix_status_t helix_op_graph_optimize(helix_op_graph_t* g, helix_op_graph_stats_t* out_stats) {
    if (!g) return HELIX_ERR_INVALID;
    helix_op_graph_stats_t st;
    memset(&st, 0, sizeof(st));
    st.node_count = g->n_nodes;

    /* Pass 1: Operator fusion */
    for (size_t i = 0; i < g->n_nodes; i++) g->nodes[i].fused_away = 0;
    for (size_t i = 0; i + 1 < g->n_nodes; i++) {
        helix_gop_node_t* a = &g->nodes[i];
        helix_gop_node_t* b = &g->nodes[i + 1];
        if (a->fused_away || b->fused_away) continue;
        if (a->kind == HELIX_GOP_RESIDUAL && b->kind == HELIX_GOP_RMSNORM &&
            b->n_inputs >= 1 && b->inputs[0] == a->id) {
            a->kind = HELIX_GOP_FUSED_RES_NORM;
            b->fused_away = 1;
            st.fused_pairs++;
        } else if (a->kind == HELIX_GOP_MATMUL && b->kind == HELIX_GOP_MATMUL &&
                   a->n_inputs == 1 && b->n_inputs == 1 && a->inputs[0] == b->inputs[0] &&
                   strcmp(a->tag, "gate") == 0 && strcmp(b->tag, "up") == 0) {
            a->kind = HELIX_GOP_FUSED_GATE_UP;
            b->fused_away = 1;
            st.fused_pairs++;
        } else if (a->kind == HELIX_GOP_RMSNORM && b->kind == HELIX_GOP_MATMUL &&
                   b->n_inputs == 1 && b->inputs[0] == a->id &&
                   strcmp(b->tag, "o_proj") == 0) {
            a->kind = HELIX_GOP_FUSED_NORM_MM;
            b->fused_away = 1;
            st.fused_pairs++;
        }
    }

    /* Pass 2: Buffer liveness & linear-scan slot reuse */
    int last_use[HELIX_OPG_MAX_NODES];
    for (size_t i = 0; i < g->n_nodes; i++) last_use[i] = (int)i;
    for (size_t i = 0; i < g->n_nodes; i++) {
        if (g->nodes[i].fused_away) continue;
        for (int k = 0; k < g->nodes[i].n_inputs; k++) {
            int src = g->nodes[i].inputs[k];
            if (src >= 0 && (size_t)src < g->n_nodes && (int)i > last_use[src]) {
                last_use[src] = (int)i;
            }
        }
    }

    uint64_t slot_sz[64] = {0};
    int slot_free_at[64];
    for (int s = 0; s < 64; s++) slot_free_at[s] = -1;
    size_t n_slots = 0;

    for (size_t i = 0; i < g->n_nodes; i++) {
        helix_gop_node_t* nd = &g->nodes[i];
        if (nd->fused_away) continue;
        st.active_nodes++;
        st.naive_bytes += nd->out_bytes;
        int chosen = -1;
        for (size_t s = 0; s < n_slots; s++) {
            if (slot_free_at[s] < (int)i) { chosen = (int)s; break; }
        }
        if (chosen < 0 && n_slots < 64) chosen = (int)n_slots++;
        if (chosen >= 0) {
            nd->buf_slot = chosen;
            slot_free_at[chosen] = last_use[i];
            if (nd->out_bytes > slot_sz[chosen]) slot_sz[chosen] = nd->out_bytes;
        }
    }
    st.buf_slots_used = n_slots;
    for (size_t s = 0; s < n_slots; s++) st.planned_bytes += slot_sz[s];
    if (out_stats) *out_stats = st;
    return HELIX_OK;
}

helix_status_t helix_op_graph_build_block(helix_op_graph_t* g, int batch, int hidden,
                                          int inter, int q_dim, int kv_dim,
                                          int is_mla, int is_moe,
                                          helix_quant_id_t weight_q) {
    if (!g || batch <= 0 || hidden <= 0 || inter <= 0) return HELIX_ERR_INVALID;
    int inp = helix_op_graph_add(g, HELIX_GOP_EMBED, NULL, 0, batch, hidden, HELIX_QT_F32, "x_in");
    int n1 = helix_op_graph_add(g, HELIX_GOP_RMSNORM, &inp, 1, batch, hidden, HELIX_QT_F32, "attn_norm");
    int q = helix_op_graph_add(g, HELIX_GOP_MATMUL, &n1, 1, batch, q_dim, weight_q, "q_proj");
    int k = helix_op_graph_add(g, HELIX_GOP_MATMUL, &n1, 1, batch, kv_dim, weight_q, "k_proj");
    int v = helix_op_graph_add(g, HELIX_GOP_MATMUL, &n1, 1, batch, kv_dim, weight_q, "v_proj");
    int rq = helix_op_graph_add(g, HELIX_GOP_ROPE, &q, 1, batch, q_dim, HELIX_QT_F32, "q_rope");
    int a_in[3] = { rq, k, v };
    int att = helix_op_graph_add(g, is_mla ? HELIX_GOP_ATTN_MLA : HELIX_GOP_ATTN_GQA,
                                 a_in, 3, batch, q_dim, HELIX_QT_F32, is_mla ? "mla" : "gqa");
    int o = helix_op_graph_add(g, HELIX_GOP_MATMUL, &att, 1, batch, hidden, weight_q, "o_proj");
    int r1_in[2] = { inp, o };
    int r1 = helix_op_graph_add(g, HELIX_GOP_RESIDUAL, r1_in, 2, batch, hidden, HELIX_QT_F32, "res1");
    int n2 = helix_op_graph_add(g, HELIX_GOP_RMSNORM, &r1, 1, batch, hidden, HELIX_QT_F32, "ffn_norm");
    int f_out;
    if (is_moe) {
        int rt = helix_op_graph_add(g, HELIX_GOP_MOE_ROUTE, &n2, 1, batch, 8, HELIX_QT_F32, "moe_route");
        int m_in[2] = { n2, rt };
        f_out = helix_op_graph_add(g, HELIX_GOP_MOE_EXPERT, m_in, 2, batch, hidden, weight_q, "moe_exps");
    } else {
        int gt = helix_op_graph_add(g, HELIX_GOP_MATMUL, &n2, 1, batch, inter, weight_q, "gate");
        int up = helix_op_graph_add(g, HELIX_GOP_MATMUL, &n2, 1, batch, inter, weight_q, "up");
        int sw_in[2] = { gt, up };
        int sw = helix_op_graph_add(g, HELIX_GOP_SWIGLU, sw_in, 2, batch, inter, HELIX_QT_F32, "swiglu");
        f_out = helix_op_graph_add(g, HELIX_GOP_MATMUL, &sw, 1, batch, hidden, weight_q, "down");
    }
    int r2_in[2] = { r1, f_out };
    (void)helix_op_graph_add(g, HELIX_GOP_RESIDUAL, r2_in, 2, batch, hidden, HELIX_QT_F32, "res2");
    return HELIX_OK;
}
