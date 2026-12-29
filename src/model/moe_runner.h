#ifndef HELIX_MOE_RUNNER_H
#define HELIX_MOE_RUNNER_H

#include "../moe/moe_engine.h"
#include "../scheduler/kv_mla.h"
#include "helix/runtime.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_MOE_MODEL_MIXTRAL     = 0, /* Standard KV + softmax top-k MoE */
    HELIX_MOE_MODEL_DEEPSEEK_V3 = 1  /* MLA latent KV + sigmoid+bias+shared DeepSeekMoE */
} helix_moe_model_kind_t;

typedef struct {
    helix_moe_model_kind_t kind;
    int n_layers;
    int vocab_size;
    int hidden_size;
    int inter_size;
    int n_heads;
    int head_dim;
    int kv_lora_rank;     /* used by DEEPSEEK_V3 */
    int rope_dim;         /* used by DEEPSEEK_V3 */
    int n_routed_experts;
    int n_shared_experts;
    int top_k;
    int max_ctx;
    float rms_norm_eps;
} helix_moe_model_cfg_t;

typedef struct helix_moe_model helix_moe_model_t;

/* Builds a deterministic small F32 MoE transformer (for synthetic E2E validation
 * until a pretrained MoE checkpoint is supplied). Connects moe_engine.c + kv_mla.c
 * directly into the real multi-layer autoregressive forward path. */
helix_status_t helix_moe_model_create_synthetic(const helix_moe_model_cfg_t* cfg,
                                                uint32_t seed,
                                                helix_moe_model_t** out);
void helix_moe_model_destroy(helix_moe_model_t* m);
void helix_moe_model_reset(helix_moe_model_t* m);

helix_status_t helix_moe_model_forward(helix_moe_model_t* m, int token_id, int pos,
                                       const float** out_logits);
helix_status_t helix_moe_model_generate_greedy(helix_moe_model_t* m,
                                               const int* prompt_ids, size_t n_prompt,
                                               int max_new, int* out_tokens, size_t* out_n);
const helix_moe_stats_t* helix_moe_model_stats(const helix_moe_model_t* m);
uint64_t helix_moe_model_kv_bytes(const helix_moe_model_t* m);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MOE_RUNNER_H */
