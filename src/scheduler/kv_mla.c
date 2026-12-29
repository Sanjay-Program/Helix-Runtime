#include "kv_mla.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct helix_mla_cache {
    helix_mla_cfg_t cfg;
    float* c_kv; /* [n_layers, max_ctx, kv_lora_rank] */
    float* k_pe; /* [n_layers, max_ctx, rope_dim] */
    uint64_t total_bytes;
};

helix_status_t helix_mla_create(const helix_mla_cfg_t* cfg, helix_mla_cache_t** out) {
    if (!cfg || !out || cfg->n_layers <= 0 || cfg->max_ctx <= 0 ||
        cfg->kv_lora_rank <= 0 || cfg->rope_dim <= 0) {
        return HELIX_ERR_INVALID;
    }
    *out = NULL;
    size_t ck_n = (size_t)cfg->n_layers * (size_t)cfg->max_ctx * (size_t)cfg->kv_lora_rank;
    size_t kp_n = (size_t)cfg->n_layers * (size_t)cfg->max_ctx * (size_t)cfg->rope_dim;
    helix_mla_cache_t* c = (helix_mla_cache_t*)calloc(1, sizeof(*c));
    if (!c) return HELIX_ERR_NOMEM;
    c->c_kv = (float*)calloc(ck_n, sizeof(float));
    c->k_pe = (float*)calloc(kp_n, sizeof(float));
    if (!c->c_kv || !c->k_pe) {
        free(c->c_kv); free(c->k_pe); free(c);
        return HELIX_ERR_NOMEM;
    }
    c->cfg = *cfg;
    c->total_bytes = (uint64_t)(ck_n + kp_n) * sizeof(float);
    *out = c;
    return HELIX_OK;
}

void helix_mla_destroy(helix_mla_cache_t* c) {
    if (!c) return;
    if (c->c_kv) { memset(c->c_kv, 0, (size_t)c->cfg.n_layers * c->cfg.max_ctx * c->cfg.kv_lora_rank * 4); free(c->c_kv); }
    if (c->k_pe) { memset(c->k_pe, 0, (size_t)c->cfg.n_layers * c->cfg.max_ctx * c->cfg.rope_dim * 4); free(c->k_pe); }
    free(c);
}

void helix_mla_reset(helix_mla_cache_t* c) {
    if (!c) return;
    memset(c->c_kv, 0, (size_t)c->cfg.n_layers * c->cfg.max_ctx * c->cfg.kv_lora_rank * 4);
    memset(c->k_pe, 0, (size_t)c->cfg.n_layers * c->cfg.max_ctx * c->cfg.rope_dim * 4);
}

uint64_t helix_mla_bytes_used(const helix_mla_cache_t* c) { return c ? c->total_bytes : 0; }

double helix_mla_compression_ratio(const helix_mla_cfg_t* cfg) {
    if (!cfg || cfg->kv_lora_rank + cfg->rope_dim <= 0) return 1.0;
    double full = (double)cfg->n_heads * (double)(cfg->nope_dim + cfg->rope_dim + cfg->v_dim);
    double mla  = (double)(cfg->kv_lora_rank + cfg->rope_dim);
    return (mla > 0.0) ? full / mla : 1.0;
}

helix_status_t helix_mla_store(helix_mla_cache_t* c, int layer, int pos,
                               const float* c_kv, const float* k_pe) {
    if (!c || !c_kv || !k_pe || layer < 0 || layer >= c->cfg.n_layers ||
        pos < 0 || pos >= c->cfg.max_ctx) {
        return HELIX_ERR_INVALID;
    }
    size_t off_ck = ((size_t)layer * c->cfg.max_ctx + (size_t)pos) * c->cfg.kv_lora_rank;
    size_t off_kp = ((size_t)layer * c->cfg.max_ctx + (size_t)pos) * c->cfg.rope_dim;
    memcpy(c->c_kv + off_ck, c_kv, (size_t)c->cfg.kv_lora_rank * sizeof(float));
    memcpy(c->k_pe + off_kp, k_pe, (size_t)c->cfg.rope_dim * sizeof(float));
    return HELIX_OK;
}

helix_status_t helix_mla_attend_latent(const helix_mla_cache_t* c, int layer, int seq_len,
                                       const float* q_nope_abs, const float* q_pe,
                                       float scale, float* out_latent) {
    if (!c || !q_nope_abs || !q_pe || !out_latent || layer < 0 || layer >= c->cfg.n_layers ||
        seq_len <= 0 || seq_len > c->cfg.max_ctx) {
        return HELIX_ERR_INVALID;
    }
    int R = c->cfg.kv_lora_rank;
    int P = c->cfg.rope_dim;
    const float* ck_base = c->c_kv + (size_t)layer * c->cfg.max_ctx * R;
    const float* kp_base = c->k_pe + (size_t)layer * c->cfg.max_ctx * P;

    /* Numerically stable online softmax over latent KV slots. */
    float m_max = -1e30f;
    float l_sum = 0.0f;
    memset(out_latent, 0, (size_t)R * sizeof(float));
    for (int t = 0; t < seq_len; t++) {
        const float* ck = ck_base + (size_t)t * R;
        const float* kp = kp_base + (size_t)t * P;
        float dot = 0.0f;
        for (int i = 0; i < R; i++) dot += q_nope_abs[i] * ck[i];
        for (int i = 0; i < P; i++) dot += q_pe[i] * kp[i];
        float sc = dot * scale;
        if (sc > m_max) {
            float corr = expf(m_max - sc);
            l_sum *= corr;
            for (int i = 0; i < R; i++) out_latent[i] *= corr;
            m_max = sc;
        }
        float w = expf(sc - m_max);
        l_sum += w;
        for (int i = 0; i < R; i++) out_latent[i] += w * ck[i];
    }
    float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < R; i++) out_latent[i] *= inv;
    return HELIX_OK;
}
