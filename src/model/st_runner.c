#define _POSIX_C_SOURCE 200809L
#include "st_runner.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const helix_tensor_desc_t* attn_norm;
    const helix_tensor_desc_t* q_proj;
    const helix_tensor_desc_t* k_proj;
    const helix_tensor_desc_t* v_proj;
    const helix_tensor_desc_t* q_norm;
    const helix_tensor_desc_t* k_norm;
    const helix_tensor_desc_t* o_proj;
    const helix_tensor_desc_t* ffn_norm;
    const helix_tensor_desc_t* gate_proj;
    const helix_tensor_desc_t* up_proj;
    const helix_tensor_desc_t* down_proj;
} st_layer_t;

struct helix_st_model {
    helix_model_bundle_t* bundle;
    const helix_arch_plugin_t* arch;
    helix_parsed_model_cfg_t cfg;
    int max_ctx;
    int pos;
    int missing_count;

    const helix_tensor_desc_t* embed;
    const helix_tensor_desc_t* final_norm;
    const helix_tensor_desc_t* lm_head;
    st_layer_t* layers;

    /* Scratch + KV cache (F32) */
    float* k_cache; /* [n_layers, max_ctx, kv_dim] */
    float* v_cache;
    float* x;
    float* xb;
    float* xb2;
    float* q;
    float* k;
    float* v;
    float* hb;
    float* hb2;
    float* logits;
    float* tmp_row; /* dequant helper */
};

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out;
    memcpy(&out, &u, 4);
    return out;
}

static void read_elem_row(const helix_tensor_desc_t* t, size_t row, size_t cols, float* dst) {
    size_t off = row * cols;
    if (t->dtype == HELIX_TD_F32) {
        memcpy(dst, ((const float*)t->data) + off, cols * sizeof(float));
    } else if (t->dtype == HELIX_TD_BF16) {
        const uint16_t* p = ((const uint16_t*)t->data) + off;
        for (size_t i = 0; i < cols; i++) dst[i] = bf16_to_f32(p[i]);
    } else if (t->dtype == HELIX_TD_F16) {
        const uint16_t* p = ((const uint16_t*)t->data) + off;
        for (size_t i = 0; i < cols; i++) dst[i] = fp16_to_f32(p[i]);
    }
}

static float read_elem_at(const helix_tensor_desc_t* t, size_t idx) {
    if (t->dtype == HELIX_TD_F32) return ((const float*)t->data)[idx];
    if (t->dtype == HELIX_TD_BF16) return bf16_to_f32(((const uint16_t*)t->data)[idx]);
    if (t->dtype == HELIX_TD_F16) return fp16_to_f32(((const uint16_t*)t->data)[idx]);
    return 0.0f;
}

static void matvec_st(const helix_tensor_desc_t* w, const float* x, float* y,
                      size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        double acc = 0.0;
        size_t off = r * cols;
        if (w->dtype == HELIX_TD_F32) {
            const float* wp = ((const float*)w->data) + off;
            for (size_t c = 0; c < cols; c++) acc += (double)wp[c] * (double)x[c];
        } else if (w->dtype == HELIX_TD_BF16) {
            const uint16_t* wp = ((const uint16_t*)w->data) + off;
            for (size_t c = 0; c < cols; c++) acc += (double)bf16_to_f32(wp[c]) * (double)x[c];
        } else if (w->dtype == HELIX_TD_F16) {
            const uint16_t* wp = ((const uint16_t*)w->data) + off;
            for (size_t c = 0; c < cols; c++) acc += (double)fp16_to_f32(wp[c]) * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

static void rmsnorm_st(float* out, const float* x, const helix_tensor_desc_t* w,
                       int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * read_elem_at(w, (size_t)i);
}

static void rope_apply_st(float* qk, int n_heads, int head_dim, int pos,
                          float theta, int is_neox) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float* v = qk + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            float ang = (float)pos * freq;
            float cv = cosf(ang), sv = sinf(ang);
            if (is_neox) {
                float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * cv - x1 * sv;
                v[i + half] = x0 * sv + x1 * cv;
            } else {
                float x0 = v[2 * i], x1 = v[2 * i + 1];
                v[2 * i]     = x0 * cv - x1 * sv;
                v[2 * i + 1] = x0 * sv + x1 * cv;
            }
        }
    }
}

static int dtype_exec_supported(helix_tensor_dtype_t dt) {
    return dt == HELIX_TD_F32 || dt == HELIX_TD_F16 || dt == HELIX_TD_BF16;
}

static const helix_tensor_desc_t* req_tensor(helix_st_model_t* m, const char* name,
                                             uint64_t r, uint64_t c, int rank) {
    const helix_tensor_desc_t* t = helix_bundle_find_tensor(m->bundle, name);
    if (!t || !dtype_exec_supported(t->dtype) || (int)t->n_dims != rank) {
        m->missing_count++;
        return NULL;
    }
    if (rank == 1 && t->dims[0] != r) { m->missing_count++; return NULL; }
    if (rank == 2 && (t->dims[0] != r || t->dims[1] != c)) { m->missing_count++; return NULL; }
    return t;
}

helix_status_t helix_st_load(const char* weights_or_index_path,
                             const char* config_json_path,
                             int max_ctx,
                             helix_st_model_t** out,
                             char* err, size_t err_cap) {
    if (!weights_or_index_path || !config_json_path || !out) return HELIX_ERR_INVALID;
    *out = NULL;

    FILE* cf = fopen(config_json_path, "rb");
    if (!cf) { if (err && err_cap) snprintf(err, err_cap, "cannot open config.json"); return HELIX_ERR_IO; }
    fseek(cf, 0, SEEK_END);
    long csz = ftell(cf);
    fseek(cf, 0, SEEK_SET);
    if (csz <= 0 || csz > 1024 * 1024) { fclose(cf); return HELIX_ERR_CORRUPT; }
    char* json = (char*)malloc((size_t)csz + 1);
    if (!json || fread(json, 1, (size_t)csz, cf) != (size_t)csz) { free(json); fclose(cf); return HELIX_ERR_IO; }
    json[csz] = '\0';
    fclose(cf);

    helix_st_model_t* m = (helix_st_model_t*)calloc(1, sizeof(*m));
    if (!m) { free(json); return HELIX_ERR_NOMEM; }
    helix_status_t st = helix_arch_parse_hf_config_json(json, (size_t)csz, &m->cfg, &m->arch, err, err_cap);
    free(json);
    if (st != HELIX_OK || !m->arch) { helix_st_destroy(m); return st == HELIX_OK ? HELIX_ERR_UNSUPPORTED : st; }

    /* Explicitly restrict to architectures with full executable forward paths. */
    if (strcmp(m->arch->id, "llama") != 0 &&
        strcmp(m->arch->id, "mistral") != 0 &&
        strcmp(m->arch->id, "qwen3") != 0) {
        if (err && err_cap) snprintf(err, err_cap, "safetensors runner does not yet execute arch '%s'", m->arch->id);
        helix_st_destroy(m);
        return HELIX_ERR_UNSUPPORTED;
    }

    const helix_parsed_model_cfg_t* c = &m->cfg;
    if (c->n_layers <= 0 || c->hidden_size <= 0 || c->intermediate_size <= 0 ||
        c->n_heads <= 0 || c->n_kv_heads <= 0 || c->head_dim <= 0 ||
        c->vocab_size <= 0 || (c->n_heads % c->n_kv_heads) != 0 || (c->head_dim & 1) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "invalid architecture dimensions in config.json");
        helix_st_destroy(m);
        return HELIX_ERR_CORRUPT;
    }
    if (m->cfg.rms_norm_eps <= 0.0f) m->cfg.rms_norm_eps = 1e-6f;
    if (m->cfg.rope_theta <= 0.0f) m->cfg.rope_theta = 10000.0f;

    st = helix_bundle_open(weights_or_index_path, &m->bundle, err, err_cap);
    if (st != HELIX_OK) { helix_st_destroy(m); return st; }

    int q_dim = c->n_heads * c->head_dim;
    int kv_dim = c->n_kv_heads * c->head_dim;
    int H = c->hidden_size, I = c->intermediate_size, V = c->vocab_size;

    m->embed = req_tensor(m, "model.embed_tokens.weight", (uint64_t)V, (uint64_t)H, 2);
    m->final_norm = req_tensor(m, "model.norm.weight", (uint64_t)H, 0, 1);
    const helix_tensor_desc_t* lm = helix_bundle_find_tensor(m->bundle, "lm_head.weight");
    if (lm) {
        m->lm_head = req_tensor(m, "lm_head.weight", (uint64_t)V, (uint64_t)H, 2);
    } else if (m->cfg.tied_embeddings && m->embed) {
        m->lm_head = m->embed;
    } else {
        m->missing_count++;
    }

    m->layers = (st_layer_t*)calloc((size_t)c->n_layers, sizeof(*m->layers));
    if (!m->layers) { helix_st_destroy(m); return HELIX_ERR_NOMEM; }

    for (int l = 0; l < c->n_layers; l++) {
        char nm[128];
        st_layer_t* ly = &m->layers[l];
        snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
        ly->attn_norm = req_tensor(m, nm, (uint64_t)H, 0, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
        ly->q_proj = req_tensor(m, nm, (uint64_t)q_dim, (uint64_t)H, 2);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
        ly->k_proj = req_tensor(m, nm, (uint64_t)kv_dim, (uint64_t)H, 2);
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
        ly->v_proj = req_tensor(m, nm, (uint64_t)kv_dim, (uint64_t)H, 2);
        if (m->arch->has_qk_norm) {
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", l);
            ly->q_norm = req_tensor(m, nm, (uint64_t)c->head_dim, 0, 1);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", l);
            ly->k_norm = req_tensor(m, nm, (uint64_t)c->head_dim, 0, 1);
        }
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
        ly->o_proj = req_tensor(m, nm, (uint64_t)H, (uint64_t)q_dim, 2);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
        ly->ffn_norm = req_tensor(m, nm, (uint64_t)H, 0, 1);
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l);
        ly->gate_proj = req_tensor(m, nm, (uint64_t)I, (uint64_t)H, 2);
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);
        ly->up_proj = req_tensor(m, nm, (uint64_t)I, (uint64_t)H, 2);
        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l);
        ly->down_proj = req_tensor(m, nm, (uint64_t)H, (uint64_t)I, 2);
    }

    if (m->missing_count > 0) {
        if (err && err_cap) snprintf(err, err_cap, "checkpoint missing or mismatched %d required tensor(s)", m->missing_count);
        helix_st_destroy(m);
        return HELIX_ERR_CORRUPT;
    }

    m->max_ctx = max_ctx > 0 ? max_ctx : (c->max_position_embeddings > 0 ? c->max_position_embeddings : 256);
    if (m->max_ctx > 4096) m->max_ctx = 4096;
    size_t kv_n = (size_t)c->n_layers * (size_t)m->max_ctx * (size_t)kv_dim;
    m->k_cache = (float*)calloc(kv_n, sizeof(float));
    m->v_cache = (float*)calloc(kv_n, sizeof(float));
    m->x = (float*)calloc((size_t)H, sizeof(float));
    m->xb = (float*)calloc((size_t)H, sizeof(float));
    m->xb2 = (float*)calloc((size_t)q_dim, sizeof(float));
    m->q = (float*)calloc((size_t)q_dim, sizeof(float));
    m->k = (float*)calloc((size_t)kv_dim, sizeof(float));
    m->v = (float*)calloc((size_t)kv_dim, sizeof(float));
    m->hb = (float*)calloc((size_t)I, sizeof(float));
    m->hb2 = (float*)calloc((size_t)I, sizeof(float));
    m->logits = (float*)calloc((size_t)V, sizeof(float));
    if (!m->k_cache || !m->v_cache || !m->x || !m->xb || !m->xb2 ||
        !m->q || !m->k || !m->v || !m->hb || !m->hb2 || !m->logits) {
        helix_st_destroy(m);
        return HELIX_ERR_NOMEM;
    }
    *out = m;
    return HELIX_OK;
}

void helix_st_destroy(helix_st_model_t* m) {
    if (!m) return;
    free(m->k_cache); free(m->v_cache);
    free(m->x); free(m->xb); free(m->xb2);
    free(m->q); free(m->k); free(m->v);
    free(m->hb); free(m->hb2); free(m->logits);
    free(m->tmp_row); free(m->layers);
    helix_bundle_close(m->bundle);
    free(m);
}

void helix_st_reset(helix_st_model_t* m) { if (m) m->pos = 0; }
const helix_parsed_model_cfg_t* helix_st_cfg(const helix_st_model_t* m) { return m ? &m->cfg : NULL; }
const helix_arch_plugin_t* helix_st_arch(const helix_st_model_t* m) { return m ? m->arch : NULL; }
int helix_st_pos(const helix_st_model_t* m) { return m ? m->pos : 0; }
int helix_st_missing_tensors(const helix_st_model_t* m) { return m ? m->missing_count : -1; }

helix_status_t helix_st_forward(helix_st_model_t* m, int token_id, int pos,
                                const float** out_logits) {
    if (!m || !out_logits || token_id < 0 || token_id >= m->cfg.vocab_size ||
        pos < 0 || pos >= m->max_ctx) {
        return HELIX_ERR_INVALID;
    }
    const helix_parsed_model_cfg_t* c = &m->cfg;
    int H = c->hidden_size, I = c->intermediate_size;
    int nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim;
    int q_dim = nh * hd, kv_dim = nkv * hd;
    int is_neox = (m->arch->rope == HELIX_ARCH_ROPE_NEOX);
    int gqa = nh / nkv;
    float scale = 1.0f / sqrtf((float)hd);

    read_elem_row(m->embed, (size_t)token_id, (size_t)H, m->x);

    for (int l = 0; l < c->n_layers; l++) {
        const st_layer_t* ly = &m->layers[l];
        rmsnorm_st(m->xb, m->x, ly->attn_norm, H, c->rms_norm_eps);
        matvec_st(ly->q_proj, m->xb, m->q, (size_t)q_dim, (size_t)H);
        matvec_st(ly->k_proj, m->xb, m->k, (size_t)kv_dim, (size_t)H);
        matvec_st(ly->v_proj, m->xb, m->v, (size_t)kv_dim, (size_t)H);

        if (m->arch->has_qk_norm && ly->q_norm && ly->k_norm) {
            for (int h = 0; h < nh; h++)
                rmsnorm_st(m->q + (size_t)h * hd, m->q + (size_t)h * hd, ly->q_norm, hd, c->rms_norm_eps);
            for (int h = 0; h < nkv; h++)
                rmsnorm_st(m->k + (size_t)h * hd, m->k + (size_t)h * hd, ly->k_norm, hd, c->rms_norm_eps);
        }

        rope_apply_st(m->q, nh, hd, pos, c->rope_theta, is_neox);
        rope_apply_st(m->k, nkv, hd, pos, c->rope_theta, is_neox);

        size_t kv_off = ((size_t)l * m->max_ctx + (size_t)pos) * kv_dim;
        memcpy(m->k_cache + kv_off, m->k, (size_t)kv_dim * sizeof(float));
        memcpy(m->v_cache + kv_off, m->v, (size_t)kv_dim * sizeof(float));

        /* Causal GQA online-softmax attention */
        for (int h = 0; h < nh; h++) {
            int kvh = h / gqa;
            const float* qh = m->q + (size_t)h * hd;
            float* oh = m->xb2 + (size_t)h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            float mx = -1e30f, lsum = 0.0f;
            for (int t = 0; t <= pos; t++) {
                size_t toff = ((size_t)l * m->max_ctx + (size_t)t) * kv_dim + (size_t)kvh * hd;
                const float* kh = m->k_cache + toff;
                const float* vh = m->v_cache + toff;
                float dot = 0.0f;
                for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                float sc = dot * scale;
                if (sc > mx) {
                    float corr = expf(mx - sc);
                    lsum *= corr;
                    for (int d = 0; d < hd; d++) oh[d] *= corr;
                    mx = sc;
                }
                float w = expf(sc - mx);
                lsum += w;
                for (int d = 0; d < hd; d++) oh[d] += w * vh[d];
            }
            float inv = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
            for (int d = 0; d < hd; d++) oh[d] *= inv;
        }

        matvec_st(ly->o_proj, m->xb2, m->xb, (size_t)H, (size_t)q_dim);
        for (int i = 0; i < H; i++) m->x[i] += m->xb[i];

        rmsnorm_st(m->xb, m->x, ly->ffn_norm, H, c->rms_norm_eps);
        matvec_st(ly->gate_proj, m->xb, m->hb, (size_t)I, (size_t)H);
        matvec_st(ly->up_proj,   m->xb, m->hb2, (size_t)I, (size_t)H);
        for (int i = 0; i < I; i++) m->hb[i] = (m->hb[i] / (1.0f + expf(-m->hb[i]))) * m->hb2[i];
        matvec_st(ly->down_proj, m->hb, m->xb, (size_t)H, (size_t)I);
        for (int i = 0; i < H; i++) m->x[i] += m->xb[i];
    }

    rmsnorm_st(m->xb, m->x, m->final_norm, H, c->rms_norm_eps);
    matvec_st(m->lm_head, m->xb, m->logits, (size_t)c->vocab_size, (size_t)H);
    m->pos = pos + 1;
    *out_logits = m->logits;
    return HELIX_OK;
}

helix_status_t helix_st_generate_greedy(helix_st_model_t* m,
                                        const int* prompt_ids, size_t n_prompt,
                                        int max_new, int* out_tokens, size_t* out_n) {
    if (!m || !prompt_ids || n_prompt == 0 || !out_tokens || max_new <= 0) return HELIX_ERR_INVALID;
    helix_st_reset(m);
    const float* lg = NULL;
    for (size_t i = 0; i < n_prompt; i++) {
        helix_status_t st = helix_st_forward(m, prompt_ids[i], (int)i, &lg);
        if (st != HELIX_OK) return st;
    }
    size_t gen = 0;
    for (int g = 0; g < max_new; g++) {
        int best = 0; float bv = lg[0];
        for (int v = 1; v < m->cfg.vocab_size; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
        out_tokens[gen++] = best;
        if (g + 1 < max_new) {
            helix_status_t st = helix_st_forward(m, best, (int)n_prompt + g, &lg);
            if (st != HELIX_OK) return st;
        }
    }
    if (out_n) *out_n = gen;
    return HELIX_OK;
}
