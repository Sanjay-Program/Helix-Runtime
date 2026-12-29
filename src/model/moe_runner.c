#include "moe_runner.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float* norm1;
    float* norm2;
    /* Attention weights */
    float* wq_nope; /* [hidden, kv_lora_rank] (MLA) or [n_heads*head_dim, hidden] (Mixtral) */
    float* wq_pe;   /* [rope_dim, hidden] (MLA only) */
    float* wkv_a;   /* [kv_lora_rank, hidden] (MLA) or [n_heads*head_dim, hidden] */
    float* wk_pe;   /* [rope_dim, hidden] (MLA) or wv (Mixtral) */
    float* wo;      /* [hidden, kv_lora_rank] (MLA) or [hidden, n_heads*head_dim] */
    /* MoE weights */
    float* router;
    float* bias;
    helix_moe_expert_f32_t* routed;
    helix_moe_expert_f32_t* shared;
    float* w_pool;
} moe_layer_t;

struct helix_moe_model {
    helix_moe_model_cfg_t cfg;
    helix_moe_stats_t stats;
    float* embed;      /* [V, H] */
    float* final_norm; /* [H] */
    float* lm_head;    /* [V, H] */
    moe_layer_t* layers;

    /* Attention state */
    helix_mla_cache_t* mla; /* DEEPSEEK_V3 */
    float* k_cache;         /* MIXTRAL */
    float* v_cache;
    uint64_t kv_bytes;

    /* Scratch */
    float *x, *xb, *att, *qn, *qp, *ck, *kp, *q_full, *k_full, *v_full, *ffn_out, *logits;
};

static float det_w(uint32_t* state) {
    *state = (*state) * 1664525u + 1013904223u;
    return ((float)((*state >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.15f;
}

static float* alloc_fill(size_t n, uint32_t* rng) {
    float* p = (float*)calloc(n, sizeof(float));
    if (!p) return NULL;
    for (size_t i = 0; i < n; i++) p[i] = det_w(rng);
    return p;
}

static void matvec(const float* W, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const float* wr = W + (size_t)r * cols;
        for (int c = 0; c < cols; c++) acc += wr[c] * x[c];
        y[r] = acc;
    }
}

static void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

helix_status_t helix_moe_model_create_synthetic(const helix_moe_model_cfg_t* cfg,
                                                uint32_t seed,
                                                helix_moe_model_t** out) {
    if (!cfg || !out || cfg->n_layers <= 0 || cfg->vocab_size <= 0 ||
        cfg->hidden_size <= 0 || cfg->inter_size <= 0 || cfg->n_routed_experts <= 0 ||
        cfg->top_k <= 0 || cfg->top_k > cfg->n_routed_experts || cfg->max_ctx <= 0) {
        return HELIX_ERR_INVALID;
    }
    *out = NULL;
    helix_moe_model_t* m = (helix_moe_model_t*)calloc(1, sizeof(*m));
    if (!m) return HELIX_ERR_NOMEM;
    m->cfg = *cfg;
    if (m->cfg.rms_norm_eps <= 0.0f) m->cfg.rms_norm_eps = 1e-6f;
    uint32_t rng = seed ? seed : 42u;
    int H = cfg->hidden_size, I = cfg->inter_size, V = cfg->vocab_size;
    int R = cfg->kv_lora_rank > 0 ? cfg->kv_lora_rank : H;
    int P = cfg->rope_dim > 0 ? cfg->rope_dim : 4;
    int qd = cfg->n_heads * cfg->head_dim;

    m->embed = alloc_fill((size_t)V * H, &rng);
    m->final_norm = (float*)calloc((size_t)H, sizeof(float));
    for (int i = 0; i < H; i++) m->final_norm[i] = 1.0f;
    m->lm_head = alloc_fill((size_t)V * H, &rng);
    m->layers = (moe_layer_t*)calloc((size_t)cfg->n_layers, sizeof(*m->layers));
    if (!m->embed || !m->final_norm || !m->lm_head || !m->layers) { helix_moe_model_destroy(m); return HELIX_ERR_NOMEM; }

    for (int l = 0; l < cfg->n_layers; l++) {
        moe_layer_t* ly = &m->layers[l];
        ly->norm1 = (float*)calloc((size_t)H, sizeof(float));
        ly->norm2 = (float*)calloc((size_t)H, sizeof(float));
        for (int i = 0; i < H; i++) { ly->norm1[i] = 1.0f; ly->norm2[i] = 1.0f; }
        if (cfg->kind == HELIX_MOE_MODEL_DEEPSEEK_V3) {
            ly->wq_nope = alloc_fill((size_t)R * H, &rng);
            ly->wq_pe   = alloc_fill((size_t)P * H, &rng);
            ly->wkv_a   = alloc_fill((size_t)R * H, &rng);
            ly->wk_pe   = alloc_fill((size_t)P * H, &rng);
            ly->wo      = alloc_fill((size_t)H * R, &rng);
        } else {
            ly->wq_nope = alloc_fill((size_t)qd * H, &rng);
            ly->wkv_a   = alloc_fill((size_t)qd * H, &rng);
            ly->wk_pe   = alloc_fill((size_t)qd * H, &rng);
            ly->wo      = alloc_fill((size_t)H * qd, &rng);
        }
        ly->router = alloc_fill((size_t)cfg->n_routed_experts * H, &rng);
        ly->bias   = alloc_fill((size_t)cfg->n_routed_experts, &rng);
        ly->routed = (helix_moe_expert_f32_t*)calloc((size_t)cfg->n_routed_experts, sizeof(*ly->routed));
        if (cfg->n_shared_experts > 0)
            ly->shared = (helix_moe_expert_f32_t*)calloc((size_t)cfg->n_shared_experts, sizeof(*ly->shared));
        size_t ex_sz = (size_t)3 * I * H;
        size_t tot_ex = (size_t)(cfg->n_routed_experts + cfg->n_shared_experts);
        ly->w_pool = alloc_fill(tot_ex * ex_sz, &rng);
        if (!ly->norm1 || !ly->norm2 || !ly->wq_nope || !ly->wkv_a || !ly->wk_pe ||
            !ly->wo || !ly->router || !ly->bias || !ly->routed || !ly->w_pool) {
            helix_moe_model_destroy(m); return HELIX_ERR_NOMEM;
        }
        float* ptr = ly->w_pool;
        for (int e = 0; e < cfg->n_routed_experts; e++) {
            ly->routed[e].gate_w = ptr; ptr += (size_t)I * H;
            ly->routed[e].up_w   = ptr; ptr += (size_t)I * H;
            ly->routed[e].down_w = ptr; ptr += (size_t)H * I;
        }
        for (int s = 0; s < cfg->n_shared_experts; s++) {
            ly->shared[s].gate_w = ptr; ptr += (size_t)I * H;
            ly->shared[s].up_w   = ptr; ptr += (size_t)I * H;
            ly->shared[s].down_w = ptr; ptr += (size_t)H * I;
        }
    }

    if (cfg->kind == HELIX_MOE_MODEL_DEEPSEEK_V3) {
        helix_mla_cfg_t mc = {
            .n_layers = cfg->n_layers, .max_ctx = cfg->max_ctx, .n_heads = cfg->n_heads,
            .kv_lora_rank = R, .nope_dim = cfg->head_dim, .rope_dim = P, .v_dim = cfg->head_dim
        };
        if (helix_mla_create(&mc, &m->mla) != HELIX_OK) { helix_moe_model_destroy(m); return HELIX_ERR_NOMEM; }
        m->kv_bytes = helix_mla_bytes_used(m->mla);
    } else {
        size_t kn = (size_t)cfg->n_layers * cfg->max_ctx * qd;
        m->k_cache = (float*)calloc(kn, sizeof(float));
        m->v_cache = (float*)calloc(kn, sizeof(float));
        if (!m->k_cache || !m->v_cache) { helix_moe_model_destroy(m); return HELIX_ERR_NOMEM; }
        m->kv_bytes = (uint64_t)kn * 2ULL * sizeof(float);
    }

    m->x = (float*)calloc((size_t)H, 4);
    m->xb = (float*)calloc((size_t)H, 4);
    m->att = (float*)calloc((size_t)(qd > R ? qd : R), 4);
    m->qn = (float*)calloc((size_t)R, 4);
    m->qp = (float*)calloc((size_t)P, 4);
    m->ck = (float*)calloc((size_t)R, 4);
    m->kp = (float*)calloc((size_t)P, 4);
    m->q_full = (float*)calloc((size_t)qd, 4);
    m->k_full = (float*)calloc((size_t)qd, 4);
    m->v_full = (float*)calloc((size_t)qd, 4);
    m->ffn_out = (float*)calloc((size_t)H, 4);
    m->logits = (float*)calloc((size_t)V, 4);
    *out = m;
    return HELIX_OK;
}

void helix_moe_model_destroy(helix_moe_model_t* m) {
    if (!m) return;
    if (m->layers) {
        for (int l = 0; l < m->cfg.n_layers; l++) {
            free(m->layers[l].norm1); free(m->layers[l].norm2);
            free(m->layers[l].wq_nope); free(m->layers[l].wq_pe);
            free(m->layers[l].wkv_a); free(m->layers[l].wk_pe);
            free(m->layers[l].wo); free(m->layers[l].router); free(m->layers[l].bias);
            free(m->layers[l].routed); free(m->layers[l].shared);
            free(m->layers[l].w_pool);
        }
        free(m->layers);
    }
    helix_mla_destroy(m->mla);
    free(m->k_cache); free(m->v_cache);
    free(m->embed); free(m->final_norm); free(m->lm_head);
    free(m->x); free(m->xb); free(m->att); free(m->qn); free(m->qp);
    free(m->ck); free(m->kp); free(m->q_full); free(m->k_full); free(m->v_full);
    free(m->ffn_out); free(m->logits);
    free(m);
}

void helix_moe_model_reset(helix_moe_model_t* m) {
    if (!m) return;
    if (m->mla) helix_mla_reset(m->mla);
    if (m->k_cache && m->v_cache) {
        size_t bytes = (size_t)m->cfg.n_layers * m->cfg.max_ctx * m->cfg.n_heads * m->cfg.head_dim * 4;
        memset(m->k_cache, 0, bytes); memset(m->v_cache, 0, bytes);
    }
}

helix_status_t helix_moe_model_forward(helix_moe_model_t* m, int token_id, int pos,
                                       const float** out_logits) {
    if (!m || !out_logits || token_id < 0 || token_id >= m->cfg.vocab_size ||
        pos < 0 || pos >= m->cfg.max_ctx) {
        return HELIX_ERR_INVALID;
    }
    const helix_moe_model_cfg_t* c = &m->cfg;
    int H = c->hidden_size, R = c->kv_lora_rank > 0 ? c->kv_lora_rank : H;
    int P = c->rope_dim > 0 ? c->rope_dim : 4;
    int qd = c->n_heads * c->head_dim;

    memcpy(m->x, m->embed + (size_t)token_id * H, (size_t)H * 4);

    helix_moe_cfg_t mc = {
        .hidden_size = H, .inter_size = c->inter_size,
        .n_routed_experts = c->n_routed_experts,
        .n_shared_experts = c->n_shared_experts,
        .top_k = c->top_k, .renorm_weights = 1,
        .route_scale = (c->kind == HELIX_MOE_MODEL_DEEPSEEK_V3) ? 2.5f : 1.0f,
        .gate_kind = (c->kind == HELIX_MOE_MODEL_DEEPSEEK_V3)
                         ? HELIX_MOE_GATE_SIGMOID
                         : HELIX_MOE_GATE_SOFTMAX
    };

    for (int l = 0; l < c->n_layers; l++) {
        const moe_layer_t* ly = &m->layers[l];
        rmsnorm(m->xb, m->x, ly->norm1, H, c->rms_norm_eps);

        if (c->kind == HELIX_MOE_MODEL_DEEPSEEK_V3) {
            /* Real MLA compressed latent KV path wired to kv_mla.c! */
            matvec(ly->wq_nope, m->xb, m->qn, R, H);
            matvec(ly->wq_pe,   m->xb, m->qp, P, H);
            matvec(ly->wkv_a,   m->xb, m->ck, R, H);
            matvec(ly->wk_pe,   m->xb, m->kp, P, H);
            helix_mla_store(m->mla, l, pos, m->ck, m->kp);
            helix_mla_attend_latent(m->mla, l, pos + 1, m->qn, m->qp, 1.0f / sqrtf((float)(R + P)), m->att);
            matvec(ly->wo, m->att, m->xb, H, R);
        } else {
            /* Standard Mixtral multi-head causal attention */
            matvec(ly->wq_nope, m->xb, m->q_full, qd, H);
            matvec(ly->wkv_a,   m->xb, m->k_full, qd, H);
            matvec(ly->wk_pe,   m->xb, m->v_full, qd, H);
            size_t off = ((size_t)l * c->max_ctx + (size_t)pos) * qd;
            memcpy(m->k_cache + off, m->k_full, (size_t)qd * 4);
            memcpy(m->v_cache + off, m->v_full, (size_t)qd * 4);
            float scale = 1.0f / sqrtf((float)c->head_dim);
            for (int h = 0; h < c->n_heads; h++) {
                const float* qh = m->q_full + (size_t)h * c->head_dim;
                float* oh = m->att + (size_t)h * c->head_dim;
                memset(oh, 0, (size_t)c->head_dim * 4);
                float mx = -1e30f, ls = 0.0f;
                for (int t = 0; t <= pos; t++) {
                    size_t toff = ((size_t)l * c->max_ctx + (size_t)t) * qd + (size_t)h * c->head_dim;
                    const float* kh = m->k_cache + toff;
                    const float* vh = m->v_cache + toff;
                    float dot = 0.0f;
                    for (int d = 0; d < c->head_dim; d++) dot += qh[d] * kh[d];
                    float sc = dot * scale;
                    if (sc > mx) {
                        float corr = expf(mx - sc); ls *= corr;
                        for (int d = 0; d < c->head_dim; d++) oh[d] *= corr;
                        mx = sc;
                    }
                    float w = expf(sc - mx); ls += w;
                    for (int d = 0; d < c->head_dim; d++) oh[d] += w * vh[d];
                }
                float inv = ls > 0.0f ? (1.0f / ls) : 0.0f;
                for (int d = 0; d < c->head_dim; d++) oh[d] *= inv;
            }
            matvec(ly->wo, m->att, m->xb, H, qd);
        }
        for (int i = 0; i < H; i++) m->x[i] += m->xb[i];

        /* Real MoE forward pass wired directly to moe_engine.c! */
        rmsnorm(m->xb, m->x, ly->norm2, H, c->rms_norm_eps);
        helix_status_t mst = helix_moe_forward_one_f32(
            &mc, ly->router,
            (c->kind == HELIX_MOE_MODEL_DEEPSEEK_V3) ? ly->bias : NULL,
            ly->routed, ly->shared, m->xb, m->ffn_out, &m->stats);
        if (mst != HELIX_OK) return mst;
        for (int i = 0; i < H; i++) m->x[i] += m->ffn_out[i];
    }

    rmsnorm(m->xb, m->x, m->final_norm, H, c->rms_norm_eps);
    matvec(m->lm_head, m->xb, m->logits, c->vocab_size, H);
    *out_logits = m->logits;
    return HELIX_OK;
}

helix_status_t helix_moe_model_generate_greedy(helix_moe_model_t* m,
                                               const int* prompt_ids, size_t n_prompt,
                                               int max_new, int* out_tokens, size_t* out_n) {
    if (!m || !prompt_ids || n_prompt == 0 || !out_tokens || max_new <= 0) return HELIX_ERR_INVALID;
    helix_moe_model_reset(m);
    const float* lg = NULL;
    for (size_t i = 0; i < n_prompt; i++) {
        helix_status_t st = helix_moe_model_forward(m, prompt_ids[i], (int)i, &lg);
        if (st != HELIX_OK) return st;
    }
    size_t gen = 0;
    for (int g = 0; g < max_new; g++) {
        int best = 0; float bv = lg[0];
        for (int v = 1; v < m->cfg.vocab_size; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
        out_tokens[gen++] = best;
        if (g + 1 < max_new) {
            helix_status_t st = helix_moe_model_forward(m, best, (int)n_prompt + g, &lg);
            if (st != HELIX_OK) return st;
        }
    }
    if (out_n) *out_n = gen;
    return HELIX_OK;
}

const helix_moe_stats_t* helix_moe_model_stats(const helix_moe_model_t* m) { return m ? &m->stats : NULL; }
uint64_t helix_moe_model_kv_bytes(const helix_moe_model_t* m) { return m ? m->kv_bytes : 0; }
