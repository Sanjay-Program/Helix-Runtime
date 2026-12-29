#ifndef HELIX_ARCH_REGISTRY_H
#define HELIX_ARCH_REGISTRY_H

#include "bdna_gguf.h"
#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_ARCH_ATTN_MHA           = 0,
    HELIX_ARCH_ATTN_GQA           = 1,
    HELIX_ARCH_ATTN_MQA           = 2,
    HELIX_ARCH_ATTN_MLA           = 3, /* Multi-head Latent Attention (DeepSeek-V2/V3) */
    HELIX_ARCH_ATTN_LINEAR_HYBRID = 4  /* Hybrid linear/gated attention */
} helix_arch_attn_t;

typedef enum {
    HELIX_ARCH_NORM_RMSNORM   = 0,
    HELIX_ARCH_NORM_LAYERNORM = 1
} helix_arch_norm_t;

typedef enum {
    HELIX_ARCH_ROPE_NONE          = 0,
    HELIX_ARCH_ROPE_NORM          = 1,
    HELIX_ARCH_ROPE_NEOX          = 2,
    HELIX_ARCH_ROPE_MLA_DECOUPLED = 3,
    HELIX_ARCH_ROPE_YARN          = 4
} helix_arch_rope_t;

typedef enum {
    HELIX_ARCH_FFN_GELU         = 0,
    HELIX_ARCH_FFN_SWIGLU       = 1,
    HELIX_ARCH_FFN_GEGLU        = 2,
    HELIX_ARCH_FFN_MOE_TOPK     = 3,
    HELIX_ARCH_FFN_DEEPSEEK_MOE = 4  /* Shared + routed experts */
} helix_arch_ffn_t;

typedef enum {
    HELIX_ARCH_KV_STANDARD        = 0,
    HELIX_ARCH_KV_GQA_PAGED       = 1,
    HELIX_ARCH_KV_MLA_LATENT      = 2,
    HELIX_ARCH_KV_RECURRENT_STATE = 3
} helix_arch_kv_t;

/* Explicit honest support classification (never inflate stage). */
typedef enum {
    HELIX_SUPPORT_PLANNED         = 0,
    HELIX_SUPPORT_CONFIG_DETECTED = 1,
    HELIX_SUPPORT_WEIGHTS_PARSED  = 2,
    HELIX_SUPPORT_MODEL_LOADED    = 3,
    HELIX_SUPPORT_CPU_TESTED      = 4,
    HELIX_SUPPORT_GPU_TESTED      = 5,
    HELIX_SUPPORT_DIST_TESTED     = 6,
    HELIX_SUPPORT_PROD_SERVING    = 7
} helix_support_stage_t;

#define HELIX_MODALITY_TEXT  (1u << 0)
#define HELIX_MODALITY_IMAGE (1u << 1)
#define HELIX_MODALITY_AUDIO (1u << 2)
#define HELIX_MODALITY_VIDEO (1u << 3)

typedef struct {
    const char* token_embed;
    const char* attn_norm;
    const char* q_proj;
    const char* k_proj;
    const char* v_proj;
    const char* q_norm;
    const char* k_norm;
    const char* o_proj;
    const char* ffn_norm;
    const char* ffn_gate;
    const char* ffn_up;
    const char* ffn_down;
    const char* moe_router;
    const char* final_norm;
    const char* lm_head;
} helix_tensor_map_t;

typedef struct {
    char id[32];                 /* canonical plugin ID, e.g. "qwen3" */
    char display_name[64];
    char gguf_arch_key[32];      /* general.architecture value */
    char hf_model_type[32];      /* Hugging Face config.json model_type */
    helix_arch_attn_t attn;
    helix_arch_norm_t norm;
    helix_arch_rope_t rope;
    helix_arch_ffn_t ffn;
    helix_arch_kv_t kv_kind;
    int has_qk_norm;
    int is_moe;
    uint32_t modalities;         /* HELIX_MODALITY_* bitmask */
    helix_support_stage_t max_stage;
    int supports_gguf;
    int supports_safetensors;
    int supports_cpu_cont_batch;
    int supports_vulkan_gpu;
    helix_tensor_map_t gguf_tensors;
    const char* notes;
} helix_arch_plugin_t;

typedef struct {
    char model_type[64];
    char arch_id[32];
    int n_layers;
    int hidden_size;
    int intermediate_size;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int max_position_embeddings;
    int n_experts;
    int n_experts_per_tok;
    int n_shared_experts;
    int kv_lora_rank;
    int q_lora_rank;
    float rms_norm_eps;
    float rope_theta;
    int tied_embeddings;
} helix_parsed_model_cfg_t;

/* Built-in registry initialization (idempotent, thread-safe after init). */
void helix_arch_registry_init(void);
size_t helix_arch_count(void);
const helix_arch_plugin_t* helix_arch_at(size_t idx);

/* Register an external architecture plugin without modifying core runtime. */
helix_status_t helix_arch_register(const helix_arch_plugin_t* plugin);

const helix_arch_plugin_t* helix_arch_find_by_id(const char* id);
const helix_arch_plugin_t* helix_arch_find_by_gguf(const char* gguf_arch);
const helix_arch_plugin_t* helix_arch_find_by_hf_type(const char* hf_model_type);
const char* helix_support_stage_name(helix_support_stage_t stage);
const char* helix_arch_attn_name(helix_arch_attn_t attn);
const char* helix_arch_ffn_name(helix_arch_ffn_t ffn);
const char* helix_arch_kv_name(helix_arch_kv_t kv);

/* Detect architecture directly from an opened GGUF v2/v3 file. */
helix_status_t helix_arch_detect_gguf(const bdna_gguf_t* gguf,
                                      const helix_arch_plugin_t** out_plugin,
                                      char* out_raw_arch, size_t raw_cap);

/* Strictly parse key fields from a Hugging Face config.json string buffer.
 * Rejects non-JSON / malformed numeric fields / missing model_type. */
helix_status_t helix_arch_parse_hf_config_json(const char* json, size_t len,
                                               helix_parsed_model_cfg_t* out,
                                               const helix_arch_plugin_t** out_plugin,
                                               char* err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_ARCH_REGISTRY_H */
