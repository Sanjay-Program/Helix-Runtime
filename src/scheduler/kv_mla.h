#ifndef HELIX_KV_MLA_H
#define HELIX_KV_MLA_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Multi-head Latent Attention (MLA) compressed KV cache (DeepSeek-V2/V3 style).
 * Instead of storing full K[n_heads, head_dim] and V[n_heads, head_dim], MLA
 * stores only:
 *   - c_kv[kv_lora_rank] (compressed latent vector)
 *   - k_pe[rope_dim]     (decoupled rotary key component) */
typedef struct {
    int n_layers;
    int max_ctx;
    int n_heads;
    int kv_lora_rank;
    int nope_dim;
    int rope_dim;
    int v_dim;
} helix_mla_cfg_t;

typedef struct helix_mla_cache helix_mla_cache_t;

helix_status_t helix_mla_create(const helix_mla_cfg_t* cfg, helix_mla_cache_t** out);
void helix_mla_destroy(helix_mla_cache_t* c);
void helix_mla_reset(helix_mla_cache_t* c);

uint64_t helix_mla_bytes_used(const helix_mla_cache_t* c);
/* Theoretical compression ratio vs standard full-KV MHA at the same dimensions. */
double helix_mla_compression_ratio(const helix_mla_cfg_t* cfg);

helix_status_t helix_mla_store(helix_mla_cache_t* c, int layer, int pos,
                               const float* c_kv, const float* k_pe);

/* Absorbed single-head MLA attention over positions [0..seq_len-1]:
 *   q_nope_abs[kv_lora_rank] = q_nope @ W_uk  (absorbed query)
 *   q_pe[rope_dim]           = decoupled RoPE query
 *   score[t] = (dot(q_nope_abs, c_kv[t]) + dot(q_pe, k_pe[t])) * scale
 *   out_latent[kv_lora_rank] = sum_t softmax(score)[t] * c_kv[t] */
helix_status_t helix_mla_attend_latent(const helix_mla_cache_t* c, int layer, int seq_len,
                                       const float* q_nope_abs, const float* q_pe,
                                       float scale, float* out_latent);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_KV_MLA_H */
