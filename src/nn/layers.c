/*
 * BDNA Neural Network Layers
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

typedef struct bdna_layer {
    bdna_op_t op;
    bdna_dtype_t dtype;
    bdna_tensor_t* weight;
    bdna_tensor_t* bias;
    bdna_tensor_t* gamma;
    bdna_tensor_t* beta;
    bdna_tensor_t* weight_norm;
    union {
        struct { int in_f, out_f; bool use_bias; } dense;
        struct { int in_c, out_c, kh, kw, sh, sw, ph, pw; bool use_bias; } conv;
        struct { int norm_shape; float eps; } ln;
        struct { int dim; float eps; } rms;
        struct { int embed, dim; } emb;
        struct { int kh, kw, sh, sw, ph, pw; } pool;
        struct { int in_f, out_f; bool use_bias; } gcn;
    } cfg;
} bdna_layer_impl_t;

bdna_layer_t* bdna_layer_dense(int in_f, int out_f, bool use_bias, bdna_dtype_t dtype) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_LINEAR; l->dtype = dtype;
    l->cfg.dense.in_f = in_f; l->cfg.dense.out_f = out_f; l->cfg.dense.use_bias = use_bias;
    int64_t ws[2] = {out_f, in_f};
    l->weight = bdna_tensor_create(ws, 2, dtype);
    if (!l->weight) { free(l); return NULL; }
    float s = sqrtf(2.0f / (in_f + out_f));
    bdna_tensor_randn(l->weight, 0.0f, s);
    if (use_bias) {
        int64_t bs[1] = {out_f};
        l->bias = bdna_tensor_create(bs, 1, dtype);
        bdna_tensor_zeros(l->bias);
    }
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_conv2d(int in_c, int out_c, int kh, int kw, int sh, int sw,
                                 int ph, int pw, bool use_bias, bdna_dtype_t dtype) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_CONV2D; l->dtype = dtype;
    l->cfg.conv.in_c = in_c; l->cfg.conv.out_c = out_c;
    l->cfg.conv.kh = kh; l->cfg.conv.kw = kw;
    l->cfg.conv.sh = sh; l->cfg.conv.sw = sw;
    l->cfg.conv.ph = ph; l->cfg.conv.pw = pw;
    l->cfg.conv.use_bias = use_bias;
    int64_t ws[4] = {out_c, in_c, kh, kw};
    l->weight = bdna_tensor_create(ws, 4, dtype);
    if (!l->weight) { free(l); return NULL; }
    float s = sqrtf(2.0f / (in_c * kh * kw));
    bdna_tensor_randn(l->weight, 0.0f, s);
    if (use_bias) {
        int64_t bs[1] = {out_c};
        l->bias = bdna_tensor_create(bs, 1, dtype);
        bdna_tensor_zeros(l->bias);
    }
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_layernorm(int norm_shape, float eps, bdna_dtype_t dtype) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_LAYERNORM; l->dtype = dtype;
    l->cfg.ln.norm_shape = norm_shape; l->cfg.ln.eps = eps;
    int64_t s[1] = {norm_shape};
    l->gamma = bdna_tensor_create(s, 1, dtype); bdna_tensor_ones(l->gamma);
    l->beta = bdna_tensor_create(s, 1, dtype); bdna_tensor_zeros(l->beta);
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_rmsnorm(int dim, float eps, bdna_dtype_t dtype) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_RMSNORM; l->dtype = dtype;
    l->cfg.rms.dim = dim; l->cfg.rms.eps = eps;
    int64_t s[1] = {dim};
    l->weight_norm = bdna_tensor_create(s, 1, dtype); bdna_tensor_ones(l->weight_norm);
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_multihead_attention(int embed_dim, int num_heads, int max_seq_len,
                                               bool causal, bdna_dtype_t dtype) {
    (void)max_seq_len;
    (void)num_heads;
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = causal ? BDNA_OP_FLASH_ATTENTION : BDNA_OP_SCALED_DOT_PRODUCT_ATTENTION;
    l->dtype = dtype;
    int64_t ws[2] = {3 * embed_dim, embed_dim};
    l->weight = bdna_tensor_create(ws, 2, dtype);
    if (!l->weight) { free(l); return NULL; }
    float s = 1.0f / sqrtf(embed_dim);
    bdna_tensor_randn(l->weight, 0.0f, s);
    int64_t os[2] = {embed_dim, embed_dim};
    l->bias = bdna_tensor_create(os, 2, dtype);  /* Reuse for output proj */
    bdna_tensor_randn(l->bias, 0.0f, s);
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_embedding(int num_emb, int emb_dim, bdna_dtype_t dtype) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_EMBEDDING; l->dtype = dtype;
    l->cfg.emb.embed = num_emb; l->cfg.emb.dim = emb_dim;
    int64_t ws[2] = {num_emb, emb_dim};
    l->weight = bdna_tensor_create(ws, 2, dtype);
    if (!l->weight) { free(l); return NULL; }
    float s = 1.0f / sqrtf(emb_dim);
    bdna_tensor_randn(l->weight, 0.0f, s);
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_maxpool2d(int kh, int kw, int sh, int sw, int ph, int pw) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_MAXPOOL2D;
    l->cfg.pool.kh = kh; l->cfg.pool.kw = kw;
    l->cfg.pool.sh = sh; l->cfg.pool.sw = sw;
    l->cfg.pool.ph = ph; l->cfg.pool.pw = pw;
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_adaptive_avgpool2d(int out_h, int out_w) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_GLOBAL_AVGPOOL2D;
    (void)out_h; (void)out_w;
    return (bdna_layer_t*)l;
}

bdna_layer_t* bdna_layer_gcn_conv(int in_f, int out_f, bool use_bias, bdna_dtype_t dtype) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)calloc(1, sizeof(bdna_layer_impl_t));
    if (!l) return NULL;
    l->op = BDNA_OP_GRAPH_SCATTER; l->dtype = dtype;
    l->cfg.gcn.in_f = in_f; l->cfg.gcn.out_f = out_f; l->cfg.gcn.use_bias = use_bias;
    int64_t ws[2] = {out_f, in_f};
    l->weight = bdna_tensor_create(ws, 2, dtype);
    if (!l->weight) { free(l); return NULL; }
    float s = sqrtf(2.0f / (in_f + out_f));
    bdna_tensor_randn(l->weight, 0.0f, s);
    if (use_bias) {
        int64_t bs[1] = {out_f};
        l->bias = bdna_tensor_create(bs, 1, dtype);
        bdna_tensor_zeros(l->bias);
    }
    return (bdna_layer_t*)l;
}

bdna_tensor_t* bdna_layer_forward(bdna_layer_t* layer, bdna_tensor_t* x) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)layer;
    if (!l || !x) return NULL;

    switch (l->op) {
        case BDNA_OP_LINEAR: {
            int batch = (int)x->shape[0];
            int in_f = l->cfg.dense.in_f;
            int out_f = l->cfg.dense.out_f;
            int64_t os[2] = {batch, out_f};
            bdna_tensor_t* out = bdna_tensor_create(os, 2, l->dtype);
            if (!out) return NULL;
            for (int b = 0; b < batch; b++) {
                bdna_gemv_f32((float*)l->weight->data, (float*)x->data + b*in_f,
                              (float*)out->data + b*out_f, out_f, in_f);
            }
            if (l->bias) {
                float* o = (float*)out->data;
                float* bias = (float*)l->bias->data;
                for (int b = 0; b < batch; b++) {
                    for (int i = 0; i < out_f; i++) o[b*out_f+i] += bias[i];
                }
            }
            return out;
        }
        case BDNA_OP_RELU: {
            bdna_tensor_t* out = bdna_tensor_create(x->shape, x->ndim, x->dtype);
            bdna_relu_f32((float*)x->data, (float*)out->data, bdna_tensor_nelements(x));
            return out;
        }
        case BDNA_OP_LAYERNORM: {
            bdna_tensor_t* out = bdna_tensor_create(x->shape, x->ndim, x->dtype);
            int batch = (int)(bdna_tensor_nelements(x) / l->cfg.ln.norm_shape);
            for (int b = 0; b < batch; b++) {
                bdna_layernorm_f32((float*)x->data + b*l->cfg.ln.norm_shape,
                                    l->gamma ? (float*)l->gamma->data : NULL,
                                    l->beta ? (float*)l->beta->data : NULL,
                                    (float*)out->data + b*l->cfg.ln.norm_shape,
                                    l->cfg.ln.norm_shape, l->cfg.ln.eps);
            }
            return out;
        }
        case BDNA_OP_RMSNORM: {
            bdna_tensor_t* out = bdna_tensor_create(x->shape, x->ndim, x->dtype);
            int batch = (int)(bdna_tensor_nelements(x) / l->cfg.rms.dim);
            for (int b = 0; b < batch; b++) {
                bdna_rmsnorm_f32((float*)x->data + b*l->cfg.rms.dim,
                                  l->weight_norm ? (float*)l->weight_norm->data : NULL,
                                  (float*)out->data + b*l->cfg.rms.dim,
                                  l->cfg.rms.dim, l->cfg.rms.eps);
            }
            return out;
        }
        case BDNA_OP_EMBEDDING: {
            int num_tokens = (int)bdna_tensor_nelements(x);
            int emb_dim = l->cfg.emb.dim;
            int64_t os[3] = {x->ndim >= 1 ? x->shape[0] : 1, 
                             x->ndim >= 2 ? x->shape[1] : num_tokens, 
                             emb_dim};
            bdna_tensor_t* out = bdna_tensor_create(os, x->ndim + 1, l->dtype);
            if (!out) return NULL;
            
            int32_t* tokens = (int32_t*)x->data; // Using I4 mapped as generic I32 for test brevity
            float* w_data = (float*)l->weight->data;
            float* o_data = (float*)out->data;
            
            for (int i = 0; i < num_tokens; i++) {
                int tok = tokens[i];
                if (tok < 0 || tok >= l->cfg.emb.embed) tok = 0; // fallback safe
                memcpy(o_data + i * emb_dim, w_data + tok * emb_dim, emb_dim * sizeof(float));
            }
            return out;
        }
        default:
            return NULL;
    }
}

void bdna_layer_free(bdna_layer_t* layer) {
    bdna_layer_impl_t* l = (bdna_layer_impl_t*)layer;
    if (!l) return;
    if (l->weight) bdna_tensor_free(l->weight);
    if (l->bias) bdna_tensor_free(l->bias);
    if (l->gamma) bdna_tensor_free(l->gamma);
    if (l->beta) bdna_tensor_free(l->beta);
    if (l->weight_norm) bdna_tensor_free(l->weight_norm);
    free(l);
}

bdna_value_t* bdna_graph_patch_embed(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* weight, bdna_value_t* bias, int patch_size, int stride) {
    if (!g || !x || !weight) return NULL;
    
    (void)patch_size;
    // ViT Patch Embedding is mathematically equivalent to a Conv2D 
    // where kernel_size == patch_size, and stride == patch_size.
    bdna_value_t* conv = bdna_graph_conv2d(g, x, weight, bias, stride, stride, 0, 0, 1, 1);
    return conv;
}

/* Phase 27: Grouped Query Attention (GQA) */
void bdna_gqa_f32(const float* q, const float* k, const float* v, float* out,
                  int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, float scale) {
                  
    int q_embed_dim = num_q_heads * head_dim;
    int kv_embed_dim = num_kv_heads * head_dim;
    int group_size = num_q_heads / num_kv_heads;
    
    // Allocate temporary attention score matrix (seq_len x seq_len)
    float* scores = (float*)bdna_workspace_alloc(seq_len * seq_len * sizeof(float));
    
    for (int b = 0; b < batch; b++) {
        const float* q_batch = q + b * seq_len * q_embed_dim;
        const float* k_batch = k + b * seq_len * kv_embed_dim;
        const float* v_batch = v + b * seq_len * kv_embed_dim;
        float* out_batch = out + b * seq_len * q_embed_dim;
        
        for (int h = 0; h < num_q_heads; h++) {
            int kv_head = h / group_size; // Map Query Head -> KV Head
            
            // Q * K^T
            for (int sq = 0; sq < seq_len; sq++) {
                const float* q_vec = q_batch + sq * q_embed_dim + h * head_dim;
                
                float max_score = -1e9f;
                for (int sk = 0; sk < seq_len; sk++) {
                    const float* k_vec = k_batch + sk * kv_embed_dim + kv_head * head_dim;
                    float score = 0.0f;
                    
                    for (int d = 0; d < head_dim; d++) {
                        score += q_vec[d] * k_vec[d];
                    }
                    score *= scale;
                    
                    scores[sq * seq_len + sk] = score;
                    if (score > max_score) max_score = score;
                }
                
                // Softmax
                float sum_exp = 0.0f;
                for (int sk = 0; sk < seq_len; sk++) {
                    float exp_val = bdna_fast_expf(scores[sq * seq_len + sk] - max_score);
                    scores[sq * seq_len + sk] = exp_val;
                    sum_exp += exp_val;
                }
                
                float inv_sum = 1.0f / sum_exp;
                for (int sk = 0; sk < seq_len; sk++) {
                    scores[sq * seq_len + sk] *= inv_sum;
                }
                
                // Score * V
                float* out_vec = out_batch + sq * q_embed_dim + h * head_dim;
                for (int d = 0; d < head_dim; d++) {
                    out_vec[d] = 0.0f;
                }
                
                for (int sk = 0; sk < seq_len; sk++) {
                    float prob = scores[sq * seq_len + sk];
                    const float* v_vec = v_batch + sk * kv_embed_dim + kv_head * head_dim;
                    
                    for (int d = 0; d < head_dim; d++) {
                        out_vec[d] += prob * v_vec[d];
                    }
                }
            }
        }
    }
}

/* ==========================================================================
 * PHASE 32: PAGED KV-CACHE ATTENTION (PagedAttention Architecture)
 * ========================================================================== */

void bdna_paged_attention_f32(const float* q, const float* k_pages, const float* v_pages, 
                              const int* block_table, float* out, 
                              int num_queries, int num_kv_blocks, int block_size, int head_dim) {
                              
    int total_kv_len = num_kv_blocks * block_size;
    float scale = 1.0f / sqrtf((float)head_dim);
    
    // Allocate temporary scores for Softmax
    float* scores = (float*)malloc(total_kv_len * sizeof(float));
    
    for (int q_idx = 0; q_idx < num_queries; q_idx++) {
        const float* q_vec = q + q_idx * head_dim;
        float max_score = -1e9f;
        
        // 1. Q * K^T across fragmented virtual memory pages
        for (int b = 0; b < num_kv_blocks; b++) {
            int physical_idx = block_table[b];
            const float* k_block = k_pages + physical_idx * (block_size * head_dim);
            
            for (int t = 0; t < block_size; t++) {
                const float* k_vec = k_block + t * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += q_vec[d] * k_vec[d];
                }
                dot *= scale;
                scores[b * block_size + t] = dot;
                if (dot > max_score) max_score = dot;
            }
        }
        
        // 2. Softmax over all scores
        float sum_exp = 0.0f;
        for (int i = 0; i < total_kv_len; i++) {
            float exp_val = bdna_fast_expf(scores[i] - max_score);
            scores[i] = exp_val;
            sum_exp += exp_val;
        }
        
        float inv_sum = 1.0f / sum_exp;
        for (int i = 0; i < total_kv_len; i++) {
            scores[i] *= inv_sum;
        }
        
        // 3. Score * V across fragmented virtual memory pages
        float* out_vec = out + q_idx * head_dim;
        for (int d = 0; d < head_dim; d++) out_vec[d] = 0.0f;
        
        for (int b = 0; b < num_kv_blocks; b++) {
            int physical_idx = block_table[b];
            const float* v_block = v_pages + physical_idx * (block_size * head_dim);
            
            for (int t = 0; t < block_size; t++) {
                float prob = scores[b * block_size + t];
                const float* v_vec = v_block + t * head_dim;
                for (int d = 0; d < head_dim; d++) {
                    out_vec[d] += prob * v_vec[d];
                }
            }
        }
    }
    
    free(scores);
}

/* ==========================================================================
 * PHASE 37: MULTI-HEAD LATENT ATTENTION (MLA) DECODE KERNEL
 * ========================================================================== */

void bdna_mla_decode_f32(const float* q, const float* c_kv, const float* w_uk, const float* w_uv, 
                         float* out, int num_queries, int seq_len, int head_dim, int latent_dim) {
    
    // We avoid ever reconstructing K and V in memory.
    // DeepSeek V2 Mathematical Trick:
    // Q_absorbed = Q @ W_uk^T
    // Attention = Softmax(Q_absorbed @ c_kv^T)
    // O_latent = Attention @ c_kv
    // Out = O_latent @ W_uv
    
    float scale = 1.0f / sqrtf((float)head_dim);
    
    float* q_absorbed = (float*)malloc(num_queries * latent_dim * sizeof(float));
    float* scores = (float*)malloc(seq_len * sizeof(float));
    float* o_latent = (float*)malloc(num_queries * latent_dim * sizeof(float));
    
    // 1. Absorb W_uk into Q
    // q: [num_queries, head_dim], w_uk: [latent_dim, head_dim]
    for (int i = 0; i < num_queries; i++) {
        for (int l = 0; l < latent_dim; l++) {
            float sum = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                sum += q[i * head_dim + d] * w_uk[l * head_dim + d]; // W_uk^T logic
            }
            q_absorbed[i * latent_dim + l] = sum * scale;
        }
    }
    
    // Process each query
    for (int i = 0; i < num_queries; i++) {
        const float* q_vec = q_absorbed + i * latent_dim;
        
        // 2. Compute Latent Dot Products: q_vec @ c_kv^T
        float max_s = -1e9f;
        for (int j = 0; j < seq_len; j++) {
            const float* c_vec = c_kv + j * latent_dim;
            float dot = 0.0f;
            for (int l = 0; l < latent_dim; l++) {
                dot += q_vec[l] * c_vec[l];
            }
            scores[j] = dot;
            if (dot > max_s) max_s = dot;
        }
        
        // 3. Softmax
        float sum_exp = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            scores[j] = expf(scores[j] - max_s);
            sum_exp += scores[j];
        }
        float inv = 1.0f / sum_exp;
        
        // 4. Compute O_latent: scores @ c_kv
        float* o_vec = o_latent + i * latent_dim;
        for (int l = 0; l < latent_dim; l++) o_vec[l] = 0.0f;
        
        for (int j = 0; j < seq_len; j++) {
            float prob = scores[j] * inv;
            const float* c_vec = c_kv + j * latent_dim;
            for (int l = 0; l < latent_dim; l++) {
                o_vec[l] += prob * c_vec[l];
            }
        }
        
        // 5. Decompress Output: O_latent @ W_uv
        // o_vec: [latent_dim], w_uv: [latent_dim, head_dim]
        float* final_out = out + i * head_dim;
        for (int d = 0; d < head_dim; d++) final_out[d] = 0.0f;
        
        for (int l = 0; l < latent_dim; l++) {
            for (int d = 0; d < head_dim; d++) {
                // Here w_uv is stored as [latent_dim, head_dim]
                final_out[d] += o_vec[l] * w_uv[l * head_dim + d];
            }
        }
    }
    
    free(q_absorbed);
    free(scores);
    free(o_latent);
}

/* ==========================================================================
 * PHASE 38: FLASH-DECODING ENGINE (SEQUENCE-PARALLEL ATTENTION)
 * ========================================================================== */

struct flash_decoding_args {
    int start_seq;
    int end_seq;
    const float* q;
    const float* k;
    const float* v;
    float* partial_out;
    float* max_score;
    float* sum_exp;
    int head_dim;
};

static void* flash_decoding_thread(void* arg) {
    struct flash_decoding_args* args = (struct flash_decoding_args*)arg;
    float scale = 1.0f / sqrtf((float)args->head_dim);
    
    // Phase 1: Find local max_score
    float m_score = -1e9f;
    for (int j = args->start_seq; j < args->end_seq; j++) {
        float dot = 0.0f;
        for (int d = 0; d < args->head_dim; d++) {
            dot += args->q[d] * args->k[j * args->head_dim + d];
        }
        dot *= scale;
        if (dot > m_score) m_score = dot;
    }
    *(args->max_score) = m_score;
    
    // Phase 2: Compute local sum_exp and partial_out
    float s_exp = 0.0f;
    float* p_out = args->partial_out;
    for (int d = 0; d < args->head_dim; d++) p_out[d] = 0.0f;
    
    for (int j = args->start_seq; j < args->end_seq; j++) {
        float dot = 0.0f;
        for (int d = 0; d < args->head_dim; d++) {
            dot += args->q[d] * args->k[j * args->head_dim + d];
        }
        dot *= scale;
        
        float prob = expf(dot - m_score);
        s_exp += prob;
        
        for (int d = 0; d < args->head_dim; d++) {
            p_out[d] += prob * args->v[j * args->head_dim + d];
        }
    }
    *(args->sum_exp) = s_exp;
    
    return NULL;
}

void bdna_flash_decoding_f32(const float* q, const float* k, const float* v, float* out, 
                             int seq_len, int head_dim, int num_threads) {
                             
    if (num_threads <= 0) num_threads = 1;
    if (num_threads > seq_len) num_threads = seq_len;
    
    pthread_t* threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
    struct flash_decoding_args* args = (struct flash_decoding_args*)malloc(num_threads * sizeof(struct flash_decoding_args));
    
    float* partial_outs = (float*)malloc(num_threads * head_dim * sizeof(float));
    float* m_scores = (float*)malloc(num_threads * sizeof(float));
    float* sum_exps = (float*)malloc(num_threads * sizeof(float));
    
    int chunk_size = seq_len / num_threads;
    
    // 1. Dispatch Sequence-Parallel Threads
    for (int t = 0; t < num_threads; t++) {
        args[t].start_seq = t * chunk_size;
        args[t].end_seq = (t == num_threads - 1) ? seq_len : (t + 1) * chunk_size;
        args[t].q = q;
        args[t].k = k;
        args[t].v = v;
        args[t].partial_out = partial_outs + t * head_dim;
        args[t].max_score = &m_scores[t];
        args[t].sum_exp = &sum_exps[t];
        args[t].head_dim = head_dim;
        
        pthread_create(&threads[t], NULL, flash_decoding_thread, &args[t]);
    }
    
    // 2. Wait for all threads to finish computing their block
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    
    // 3. Online Softmax Reduction across threads
    float global_max = -1e9f;
    for (int t = 0; t < num_threads; t++) {
        if (m_scores[t] > global_max) global_max = m_scores[t];
    }
    
    float global_sum = 0.0f;
    for (int d = 0; d < head_dim; d++) out[d] = 0.0f;
    
    for (int t = 0; t < num_threads; t++) {
        float rescale = expf(m_scores[t] - global_max);
        global_sum += rescale * sum_exps[t];
        for (int d = 0; d < head_dim; d++) {
            out[d] += rescale * partial_outs[t * head_dim + d];
        }
    }
    
    float inv_global_sum = 1.0f / global_sum;
    for (int d = 0; d < head_dim; d++) {
        out[d] *= inv_global_sum;
    }
    
    free(threads);
    free(args);
    free(partial_outs);
    free(m_scores);
    free(sum_exps);
}

/* ==========================================================================
 * PHASE 43: GROUPED-QUERY ATTENTION (GQA) ENGINE
 * ========================================================================== */

void bdna_gqa_forward_f32(const float* q, const float* k, const float* v, float* out, 
                          int batch_size, int seq_len, int num_q_heads, int num_kv_heads, int head_dim) {
    int group_size = num_q_heads / num_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    
    // Allocate scoring buffer once
    float* scores = (float*)malloc(seq_len * sizeof(float));
    
    // Layout assumption: [batch_size, num_heads, seq_len, head_dim]
    for (int b = 0; b < batch_size; b++) {
        for (int h_q = 0; h_q < num_q_heads; h_q++) {
            
            // Core GQA Logic: Map Query Head to Shared KV Head
            int h_kv = h_q / group_size;
            
            const float* q_head = q + b * (num_q_heads * seq_len * head_dim) + h_q * (seq_len * head_dim);
            const float* k_head = k + b * (num_kv_heads * seq_len * head_dim) + h_kv * (seq_len * head_dim);
            const float* v_head = v + b * (num_kv_heads * seq_len * head_dim) + h_kv * (seq_len * head_dim);
            float* out_head = out + b * (num_q_heads * seq_len * head_dim) + h_q * (seq_len * head_dim);
            
            for (int t = 0; t < seq_len; t++) {
                const float* qt = q_head + t * head_dim;
                float* out_t = out_head + t * head_dim;
                
                for (int d = 0; d < head_dim; d++) out_t[d] = 0.0f;
                
                float max_score = -1e9f;
                
                // 1. Q @ K^T
                for (int src = 0; src < seq_len; src++) {
                    const float* k_src = k_head + src * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        dot += qt[d] * k_src[d];
                    }
                    dot *= scale;
                    scores[src] = dot;
                    if (dot > max_score) max_score = dot;
                }
                
                // 2. Softmax
                float sum_exp = 0.0f;
                for (int src = 0; src < seq_len; src++) {
                    scores[src] = expf(scores[src] - max_score);
                    sum_exp += scores[src];
                }
                float inv_sum = 1.0f / sum_exp;
                for (int src = 0; src < seq_len; src++) {
                    scores[src] *= inv_sum;
                }
                
                // 3. Scores @ V
                for (int src = 0; src < seq_len; src++) {
                    const float* v_src = v_head + src * head_dim;
                    float score = scores[src];
                    for (int d = 0; d < head_dim; d++) {
                        out_t[d] += score * v_src[d];
                    }
                }
            }
        }
    }
    
    free(scores);
}

/* ==========================================================================
 * PHASE 46: ACTIVATION CHECKPOINTING ENGINE
 * ========================================================================== */

static void bdna_matmul_sim(const float* A, const float* B, float* C, int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

static void bdna_matmul_transB_sim(const float* A, const float* B_T, float* C, int M, int K, int N) {
    // B_T is actually B, but we treat it as transposed for gradient w.r.t input
    // C = A @ B^T  => C[i, j] = sum_k(A[i, k] * B_T[j, k])
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += A[i * K + k] * B_T[j * K + k]; // Note B_T access
            C[i * N + j] = sum;
        }
    }
}

static void bdna_matmul_transA_sim(const float* A_T, const float* B, float* C, int M, int K, int N) {
    // C = A^T @ B => C[i, j] = sum_k(A_T[k, i] * B[k, j])
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += A_T[k * M + i] * B[k * N + j];
            C[i * N + j] = sum;
        }
    }
}

static void bdna_relu_sim(float* A, int size) {
    for (int i = 0; i < size; i++) if (A[i] < 0.0f) A[i] = 0.0f;
}

static void bdna_relu_backward_sim(float* dA, const float* A, int size) {
    for (int i = 0; i < size; i++) if (A[i] <= 0.0f) dA[i] = 0.0f;
}

void bdna_checkpointed_ffn_forward_f32(const float* x, const float* w0, const float* w1, const float* w2, const float* w3,
                                       float* a2_checkpoint, float* out, int batch_size, int dim) {
    int size = batch_size * dim;
    float* a1 = (float*)malloc(size * sizeof(float));
    float* a3 = (float*)malloc(size * sizeof(float));
    
    // Layer 0 -> A1 (NOT SAVED)
    bdna_matmul_sim(x, w0, a1, batch_size, dim, dim);
    bdna_relu_sim(a1, size);
    
    // Layer 1 -> A2 (CHECKPOINT SAVED)
    bdna_matmul_sim(a1, w1, a2_checkpoint, batch_size, dim, dim);
    bdna_relu_sim(a2_checkpoint, size);
    free(a1); // Discard memory
    
    // Layer 2 -> A3 (NOT SAVED)
    bdna_matmul_sim(a2_checkpoint, w2, a3, batch_size, dim, dim);
    bdna_relu_sim(a3, size);
    
    // Layer 3 -> OUT (SAVED for loss computation)
    bdna_matmul_sim(a3, w3, out, batch_size, dim, dim);
    bdna_relu_sim(out, size);
    free(a3); // Discard memory
}

void bdna_checkpointed_ffn_backward_f32(const float* x, const float* w0, const float* w1, const float* w2, const float* w3,
                                        const float* a2_checkpoint, const float* d_out,
                                        float* dw0, float* dw1, float* dw2, float* dw3, int batch_size, int dim) {
    int size = batch_size * dim;
    
    // Allocate temporary buffers for backward pass
    float* a3 = (float*)malloc(size * sizeof(float));
    float* da3 = (float*)malloc(size * sizeof(float));
    float* da2 = (float*)malloc(size * sizeof(float));
    float* a1 = (float*)malloc(size * sizeof(float));
    float* da1 = (float*)malloc(size * sizeof(float));
    
    // --- RECOMPUTE LAYER 2 ---
    // A3 was discarded, recompute it instantly from A2 checkpoint!
    bdna_matmul_sim(a2_checkpoint, w2, a3, batch_size, dim, dim);
    bdna_relu_sim(a3, size);
    
    // --- BACKWARD LAYER 3 ---
    // dW3 = A3^T @ d_out
    bdna_matmul_transA_sim(a3, d_out, dw3, dim, batch_size, dim);
    // dA3 = d_out @ W3^T
    bdna_matmul_transB_sim(d_out, w3, da3, batch_size, dim, dim);
    bdna_relu_backward_sim(da3, a3, size); // Mask with recomputed A3
    
    // --- BACKWARD LAYER 2 ---
    // dW2 = A2^T @ dA3 (A2 is in memory as checkpoint)
    bdna_matmul_transA_sim(a2_checkpoint, da3, dw2, dim, batch_size, dim);
    // dA2 = dA3 @ W2^T
    bdna_matmul_transB_sim(da3, w2, da2, batch_size, dim, dim);
    bdna_relu_backward_sim(da2, a2_checkpoint, size); // Mask with A2
    
    // --- RECOMPUTE LAYER 0 ---
    // A1 was discarded, recompute it instantly from X!
    bdna_matmul_sim(x, w0, a1, batch_size, dim, dim);
    bdna_relu_sim(a1, size);
    
    // --- BACKWARD LAYER 1 ---
    // dW1 = A1^T @ dA2
    bdna_matmul_transA_sim(a1, da2, dw1, dim, batch_size, dim);
    // dA1 = dA2 @ W1^T
    bdna_matmul_transB_sim(da2, w1, da1, batch_size, dim, dim);
    bdna_relu_backward_sim(da1, a1, size); // Mask with recomputed A1
    
    // --- BACKWARD LAYER 0 ---
    // dW0 = X^T @ dA1
    bdna_matmul_transA_sim(x, da1, dw0, dim, batch_size, dim);
    
    // Cleanup dynamically recomputed memory
    free(a1); free(a3);
    free(da1); free(da2); free(da3);
}

/* ==========================================================================
 * PHASE 50: INT8 KV-CACHE QUANTIZATION ENGINE
 * ========================================================================== */

void bdna_attention_int8_kv_f32(const float* q, const int8_t* k_int8, const int8_t* v_int8, 
                                const float* k_scales, const float* k_zps, 
                                const float* v_scales, const float* v_zps, 
                                float* out, int seq_len, int head_dim) {
    
    float scale_factor = 1.0f / sqrtf((float)head_dim);
    float* attn_scores = (float*)malloc(seq_len * seq_len * sizeof(float));
    
    // 1. Compute Q * K^T (Dynamically dequantizing K on the fly)
    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j <= i; j++) { // Causal masking
            float sum = 0.0f;
            float k_scale = k_scales[j];
            float k_zp = k_zps[j];
            
            for (int d = 0; d < head_dim; d++) {
                // Mathematical Decompression of KV-Cache!
                float k_val = ((float)k_int8[j * head_dim + d] + 128.0f) * k_scale + k_zp;
                sum += q[i * head_dim + d] * k_val;
            }
            attn_scores[i * seq_len + j] = sum * scale_factor;
        }
        for (int j = i + 1; j < seq_len; j++) {
            attn_scores[i * seq_len + j] = -1e9f; // Future tokens masked
        }
    }
    
    // 2. Softmax
    for (int i = 0; i < seq_len; i++) {
        float max_val = -1e9f;
        for (int j = 0; j <= i; j++) {
            if (attn_scores[i * seq_len + j] > max_val) {
                max_val = attn_scores[i * seq_len + j];
            }
        }
        
        float sum_exp = 0.0f;
        for (int j = 0; j <= i; j++) {
            float exp_val = expf(attn_scores[i * seq_len + j] - max_val);
            attn_scores[i * seq_len + j] = exp_val;
            sum_exp += exp_val;
        }
        
        for (int j = 0; j <= i; j++) {
            attn_scores[i * seq_len + j] /= sum_exp;
        }
    }
    
    // 3. Compute Attn * V (Dynamically dequantizing V on the fly)
    for (int i = 0; i < seq_len; i++) {
        for (int d = 0; d < head_dim; d++) {
            float sum = 0.0f;
            for (int j = 0; j <= i; j++) {
                // Mathematical Decompression of KV-Cache!
                float v_scale = v_scales[j];
                float v_zp = v_zps[j];
                float v_val = ((float)v_int8[j * head_dim + d] + 128.0f) * v_scale + v_zp;
                
                sum += attn_scores[i * seq_len + j] * v_val;
            }
            out[i * head_dim + d] = sum;
        }
    }
    
    free(attn_scores);
}

/* ==========================================================================
 * PHASE 52: PRECOMPUTED ROPE CACHING ENGINE
 * ========================================================================== */

void bdna_rope_cache_init(bdna_rope_cache_t* cache, int max_seq_len, int head_dim, float base) {
    cache->max_seq_len = max_seq_len;
    cache->head_dim = head_dim;
    int cache_size = max_seq_len * (head_dim / 2);
    
    // Allocate highly contiguous cache blocks
    cache->sin_cache = (float*)malloc(cache_size * sizeof(float));
    cache->cos_cache = (float*)malloc(cache_size * sizeof(float));
    
    // Mathematically precompute all angles for all positions
    for (int pos = 0; pos < max_seq_len; pos++) {
        for (int i = 0; i < head_dim / 2; i++) {
            float freq = 1.0f / powf(base, (float)(2 * i) / (float)head_dim);
            float theta = (float)pos * freq;
            
            // Execute heavy trigonometry ONLY ONCE at model load time
            cache->sin_cache[pos * (head_dim / 2) + i] = sinf(theta);
            cache->cos_cache[pos * (head_dim / 2) + i] = cosf(theta);
        }
    }
}

void bdna_rope_cache_destroy(bdna_rope_cache_t* cache) {
    if (cache->sin_cache) { free(cache->sin_cache); cache->sin_cache = NULL; }
    if (cache->cos_cache) { free(cache->cos_cache); cache->cos_cache = NULL; }
}

void bdna_apply_cached_rope_f32(float* q, float* k, int seq_len, int num_q_heads, int num_kv_heads, bdna_rope_cache_t* cache) {
    int head_dim = cache->head_dim;
    int half_dim = head_dim / 2;
    
    for (int pos = 0; pos < seq_len; pos++) {
        // O(1) Memory Lookup!
        float* sin_cached = &cache->sin_cache[pos * half_dim];
        float* cos_cached = &cache->cos_cache[pos * half_dim];
        
        // Apply to Q
        for (int h = 0; h < num_q_heads; h++) {
            float* q_head = &q[pos * (num_q_heads * head_dim) + h * head_dim];
            for (int i = 0; i < half_dim; i++) {
                float q0 = q_head[i];
                float q1 = q_head[i + half_dim];
                
                float sin_val = sin_cached[i];
                float cos_val = cos_cached[i];
                
                q_head[i]            = q0 * cos_val - q1 * sin_val;
                q_head[i + half_dim] = q1 * cos_val + q0 * sin_val;
            }
        }
        
        // Apply to K
        for (int h = 0; h < num_kv_heads; h++) {
            float* k_head = &k[pos * (num_kv_heads * head_dim) + h * head_dim];
            for (int i = 0; i < half_dim; i++) {
                float k0 = k_head[i];
                float k1 = k_head[i + half_dim];
                
                float sin_val = sin_cached[i];
                float cos_val = cos_cached[i];
                
                k_head[i]            = k0 * cos_val - k1 * sin_val;
                k_head[i + half_dim] = k1 * cos_val + k0 * sin_val;
            }
        }
    }
}

/* ==========================================================================
 * PHASE 54: GATED LINEAR ATTENTION (GLA) ENGINE
 * ========================================================================== */

void bdna_gla_forward_f32(const float* q, const float* k, const float* v, const float* f, float* out, float* hidden_state, int seq_len, int head_dim) {
    // hidden_state is a recurrent matrix of size [head_dim * head_dim]
    // It entirely replaces the O(N) KV-Cache!
    
    for (int t = 0; t < seq_len; t++) {
        const float* qt = &q[t * head_dim];
        const float* kt = &k[t * head_dim];
        const float* vt = &v[t * head_dim];
        const float* ft = &f[t * head_dim]; // Forget gate
        float* ot = &out[t * head_dim];
        
        // 1. Recurrent State Update: H_t = F_t (x) H_{t-1} + K_t (x) V_t
        for (int i = 0; i < head_dim; i++) {
            for (int j = 0; j < head_dim; j++) {
                // The forget gate decays the hidden state, bridging RNNs and Attention
                float forget = ft[j];
                hidden_state[i * head_dim + j] = (hidden_state[i * head_dim + j] * forget) + (kt[i] * vt[j]);
            }
        }
        
        // 2. Compute Token Output: O_t = Q_t * H_t
        for (int j = 0; j < head_dim; j++) {
            float sum = 0.0f;
            for (int i = 0; i < head_dim; i++) {
                sum += qt[i] * hidden_state[i * head_dim + j];
            }
            ot[j] = sum;
        }
    }
}

/* ==========================================================================
 * PHASE 57: BITLINEAR 1.58-BIT FAST INTEGER ADD ENGINE
 * ========================================================================== */

void bdna_bitlinear_forward(const int8_t* x_int8, const int8_t* w_ternary, int32_t* out_int32, int in_features, int out_features) {
    // Standard GEMM requires power-hungry Floating Point Multiply-Accumulate (MAC).
    // BitNet b1.58 uses purely Integer Addition/Subtraction, eliminating multiplication!
    
    for (int o = 0; o < out_features; o++) {
        int32_t sum = 0; // Accumulate in 32-bit to perfectly prevent overflow
        
        for (int i = 0; i < in_features; i++) {
            int8_t x_val = x_int8[i];
            int8_t w_val = w_ternary[o * in_features + i]; // Strictly {-1, 0, 1}
            
            // NO MULTIPLICATION INSTRUCTION USED!
            if (w_val == 1) {
                sum += x_val;
            } else if (w_val == -1) {
                sum -= x_val;
            }
            // If w_val == 0, completely skip compute!
        }
        
        out_int32[o] = sum;
    }
}

/* ==========================================================================
 * PHASE 59: ATTENTION SINKS ENGINE (STREAMING-LLM)
 * ========================================================================== */

bdna_streaming_llm_cache_t* bdna_streaming_llm_cache_create(int max_window_size, int sink_size, int head_dim) {
    bdna_streaming_llm_cache_t* cache = (bdna_streaming_llm_cache_t*)malloc(sizeof(bdna_streaming_llm_cache_t));
    cache->max_window_size = max_window_size;
    cache->sink_size = sink_size;
    cache->current_seq_len = 0;
    cache->head_dim = head_dim;
    cache->k_cache = (float*)calloc(max_window_size * head_dim, sizeof(float));
    cache->v_cache = (float*)calloc(max_window_size * head_dim, sizeof(float));
    return cache;
}

void bdna_attention_sink_insert(bdna_streaming_llm_cache_t* cache, const float* k_token, const float* v_token) {
    int target_idx = 0;
    
    if (cache->current_seq_len < cache->sink_size) {
        // Phase 1: Locking the Attention Sinks!
        // These foundational tokens are permanently preserved at the start of the KV-cache.
        target_idx = cache->current_seq_len;
    } else {
        // Phase 2: Rolling Window for all subsequent tokens.
        // Once the sinks are secured, the rest of the cache acts as an O(1) rolling memory window!
        int rolling_window_size = cache->max_window_size - cache->sink_size;
        int relative_idx = (cache->current_seq_len - cache->sink_size) % rolling_window_size;
        target_idx = cache->sink_size + relative_idx;
    }
    
    // Copy the token vectors into the dynamically computed cache slot
    for (int i = 0; i < cache->head_dim; i++) {
        cache->k_cache[target_idx * cache->head_dim + i] = k_token[i];
        cache->v_cache[target_idx * cache->head_dim + i] = v_token[i];
    }
    
    cache->current_seq_len++;
}

void bdna_streaming_llm_cache_destroy(bdna_streaming_llm_cache_t* cache) {
    if (cache) {
        free(cache->k_cache);
        free(cache->v_cache);
        free(cache);
    }
}

/* ==========================================================================
 * PHASE 60: HEAVY HITTER ORACLE (H2O) DYNAMIC KV-CACHE EVICTION ENGINE
 * ========================================================================== */

bdna_h2o_cache_t* bdna_h2o_cache_create(int max_capacity, int head_dim) {
    bdna_h2o_cache_t* cache = (bdna_h2o_cache_t*)malloc(sizeof(bdna_h2o_cache_t));
    cache->max_capacity = max_capacity;
    cache->current_size = 0;
    cache->head_dim = head_dim;
    cache->k_cache = (float*)calloc(max_capacity * head_dim, sizeof(float));
    cache->v_cache = (float*)calloc(max_capacity * head_dim, sizeof(float));
    cache->accum_attention = (float*)calloc(max_capacity, sizeof(float));
    return cache;
}

void bdna_h2o_cache_insert(bdna_h2o_cache_t* cache, const float* k_token, const float* v_token, float attention_score) {
    if (cache->current_size < cache->max_capacity) {
        // Cache is not full, standard insertion
        int idx = cache->current_size;
        for (int i = 0; i < cache->head_dim; i++) {
            cache->k_cache[idx * cache->head_dim + i] = k_token[i];
            cache->v_cache[idx * cache->head_dim + i] = v_token[i];
        }
        cache->accum_attention[idx] = attention_score;
        cache->current_size++;
    } else {
        // CACHE IS FULL! H2O SEMANTIC EVICTION INITIATED!
        // We must find the "Least Heavy Hitter" (the token with the lowest accumulated attention score).
        // CRITICAL: We ALWAYS protect Index 0 (The Local Attention Sink).
        
        int evict_idx = 1;
        float min_score = cache->accum_attention[1];
        
        for (int i = 2; i < cache->max_capacity; i++) {
            if (cache->accum_attention[i] < min_score) {
                min_score = cache->accum_attention[i];
                evict_idx = i;
            }
        }
        
        // Dynamically evict the garbage token and shift the semantic Heavy Hitters down!
        for (int i = evict_idx; i < cache->max_capacity - 1; i++) {
            for (int d = 0; d < cache->head_dim; d++) {
                cache->k_cache[i * cache->head_dim + d] = cache->k_cache[(i + 1) * cache->head_dim + d];
                cache->v_cache[i * cache->head_dim + d] = cache->v_cache[(i + 1) * cache->head_dim + d];
            }
            cache->accum_attention[i] = cache->accum_attention[i + 1];
        }
        
        // Insert the newly generated token at the end of the array
        int last_idx = cache->max_capacity - 1;
        for (int d = 0; d < cache->head_dim; d++) {
            cache->k_cache[last_idx * cache->head_dim + d] = k_token[d];
            cache->v_cache[last_idx * cache->head_dim + d] = v_token[d];
        }
        cache->accum_attention[last_idx] = attention_score;
    }
}

void bdna_h2o_cache_destroy(bdna_h2o_cache_t* cache) {
    if (cache) {
        free(cache->k_cache);
        free(cache->v_cache);
        free(cache->accum_attention);
        free(cache);
    }
}

/* ==========================================================================
 * PHASE 63: YaRN DYNAMIC ROPE SCALING ENGINE (CONTEXT EXTENSION)
 * ========================================================================== */

void bdna_yarn_rope_f32(float* q, float* k, int seq_len, int num_q_heads, int num_kv_heads, 
                        int head_dim, float base, float scale_factor, float original_max_seq_len) {
    
    // YaRN Hyperparameters (typical values for LLaMA context extension)
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    
    float mscale = 0.1f * logf(scale_factor) + 1.0f; // YaRN attention multiplier scale
    
    for (int pos = 0; pos < seq_len; pos++) {
        for (int d = 0; d < head_dim; d += 2) {
            
            // Calculate standard RoPE frequency
            float theta = powf(base, -((float)d / head_dim));
            
            // Calculate wavelength
            float wavelength = (2.0f * 3.1415926535f) / theta;
            
            // YaRN Extrapolation vs Interpolation logic
            float ramp = 1.0f;
            
            if (wavelength < beta_fast) {
                // High frequency (local context): Do not scale (Extrapolate)
                ramp = 0.0f;
            } else if (wavelength > beta_slow * original_max_seq_len) {
                // Low frequency (global context): Fully scale (Interpolate)
                ramp = 1.0f;
            } else {
                // Smooth cosine ramp transition between bounds
                float d_factor = (wavelength - beta_fast) / (beta_slow * original_max_seq_len - beta_fast);
                ramp = 1.0f - d_factor; 
            }
            
            // Apply YaRN scaling to the frequency
            float yarn_theta = theta * (1.0f - ramp + ramp / scale_factor);
            
            float angle = pos * yarn_theta;
            float cos_val = cosf(angle) * mscale;
            float sin_val = sinf(angle) * mscale;
            
            // Apply to Q
            for (int h = 0; h < num_q_heads; h++) {
                int idx = pos * (num_q_heads * head_dim) + h * head_dim + d;
                float q0 = q[idx];
                float q1 = q[idx + 1];
                q[idx] = q0 * cos_val - q1 * sin_val;
                q[idx + 1] = q0 * sin_val + q1 * cos_val;
            }
            
            // Apply to K
            for (int h = 0; h < num_kv_heads; h++) {
                int idx = pos * (num_kv_heads * head_dim) + h * head_dim + d;
                float k0 = k[idx];
                float k1 = k[idx + 1];
                k[idx] = k0 * cos_val - k1 * sin_val;
                k[idx + 1] = k0 * sin_val + k1 * cos_val;
            }
        }
    }
}

/* ==========================================================================
 * PHASE 64: EARLY EXIT LAYER-SKIPPING ENGINE (DYNAMIC DEPTH INFERENCE)
 * ========================================================================== */

int bdna_early_exit_eval_f32(const float* hidden_state, const float* lm_head_weight, 
                             int hidden_dim, int vocab_size, float confidence_threshold, int* out_token_id) {
    
    float max_logit = -1e9f;
    float* logits = (float*)malloc(vocab_size * sizeof(float));
    
    // 1. Project intermediate hidden state to LM Head
    for (int v = 0; v < vocab_size; v++) {
        float logit = 0.0f;
        for (int d = 0; d < hidden_dim; d++) {
            logit += hidden_state[d] * lm_head_weight[v * hidden_dim + d];
        }
        logits[v] = logit;
        if (logit > max_logit) {
            max_logit = logit;
        }
    }
    
    // 2. Compute Softmax Confidence
    float sum_exp = 0.0f;
    float max_prob = 0.0f;
    int best_token = 0;
    
    for (int v = 0; v < vocab_size; v++) {
        float prob = expf(logits[v] - max_logit);
        logits[v] = prob;
        sum_exp += prob;
    }
    
    for (int v = 0; v < vocab_size; v++) {
        float final_prob = logits[v] / sum_exp;
        if (final_prob > max_prob) {
            max_prob = final_prob;
            best_token = v;
        }
    }
    
    free(logits);
    
    // 3. Early Exit Trigger
    if (max_prob >= confidence_threshold) {
        if (out_token_id) *out_token_id = best_token;
        return 1; // Trigger Abort! We found the token early!
    }
    
    return 0; // Confidence too low. Continue to next layer.
}
