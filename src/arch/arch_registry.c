#define _POSIX_C_SOURCE 200809L
#include "arch_registry.h"

#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define HELIX_MAX_ARCH_PLUGINS 32

static pthread_mutex_t g_arch_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_arch_inited = 0;
static helix_arch_plugin_t g_arch_plugins[HELIX_MAX_ARCH_PLUGINS];
static size_t g_arch_count = 0;

static void add_builtin(const helix_arch_plugin_t* p) {
    if (g_arch_count < HELIX_MAX_ARCH_PLUGINS) {
        g_arch_plugins[g_arch_count++] = *p;
    }
}

static void init_locked(void) {
    if (g_arch_inited) return;
    g_arch_inited = 1;
    g_arch_count = 0;

    static const helix_tensor_map_t k_llama_map = {
        .token_embed = "token_embd.weight",
        .attn_norm   = "blk.%d.attn_norm.weight",
        .q_proj      = "blk.%d.attn_q.weight",
        .k_proj      = "blk.%d.attn_k.weight",
        .v_proj      = "blk.%d.attn_v.weight",
        .q_norm      = NULL,
        .k_norm      = NULL,
        .o_proj      = "blk.%d.attn_output.weight",
        .ffn_norm    = "blk.%d.ffn_norm.weight",
        .ffn_gate    = "blk.%d.ffn_gate.weight",
        .ffn_up      = "blk.%d.ffn_up.weight",
        .ffn_down    = "blk.%d.ffn_down.weight",
        .moe_router  = NULL,
        .final_norm  = "output_norm.weight",
        .lm_head     = "output.weight"
    };

    static const helix_tensor_map_t k_qwen3_map = {
        .token_embed = "token_embd.weight",
        .attn_norm   = "blk.%d.attn_norm.weight",
        .q_proj      = "blk.%d.attn_q.weight",
        .k_proj      = "blk.%d.attn_k.weight",
        .v_proj      = "blk.%d.attn_v.weight",
        .q_norm      = "blk.%d.attn_q_norm.weight",
        .k_norm      = "blk.%d.attn_k_norm.weight",
        .o_proj      = "blk.%d.attn_output.weight",
        .ffn_norm    = "blk.%d.ffn_norm.weight",
        .ffn_gate    = "blk.%d.ffn_gate.weight",
        .ffn_up      = "blk.%d.ffn_up.weight",
        .ffn_down    = "blk.%d.ffn_down.weight",
        .moe_router  = NULL,
        .final_norm  = "output_norm.weight",
        .lm_head     = "output.weight"
    };

    static const helix_tensor_map_t k_moe_map = {
        .token_embed = "token_embd.weight",
        .attn_norm   = "blk.%d.attn_norm.weight",
        .q_proj      = "blk.%d.attn_q.weight",
        .k_proj      = "blk.%d.attn_k.weight",
        .v_proj      = "blk.%d.attn_v.weight",
        .q_norm      = NULL,
        .k_norm      = NULL,
        .o_proj      = "blk.%d.attn_output.weight",
        .ffn_norm    = "blk.%d.ffn_norm.weight",
        .ffn_gate    = "blk.%d.ffn_gate_exps.weight",
        .ffn_up      = "blk.%d.ffn_up_exps.weight",
        .ffn_down    = "blk.%d.ffn_down_exps.weight",
        .moe_router  = "blk.%d.ffn_gate_inp.weight",
        .final_norm  = "output_norm.weight",
        .lm_head     = "output.weight"
    };

    helix_arch_plugin_t builtins[] = {
        {
            .id = "qwen3", .display_name = "Qwen3 Dense",
            .gguf_arch_key = "qwen3", .hf_model_type = "qwen3",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NEOX, .ffn = HELIX_ARCH_FFN_SWIGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 1, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_PROD_SERVING,
            .supports_gguf = 1, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 1, .supports_vulkan_gpu = 1,
            .gguf_tensors = k_qwen3_map,
            .notes = "Verified CPU (0.6B/1.7B/4B), continuous batching (4.3), and Vulkan Q4_K/Q6_K (0.6B, 4.5)."
        },
        {
            .id = "qwen2", .display_name = "Qwen2 / Qwen2.5 Dense",
            .gguf_arch_key = "qwen2", .hf_model_type = "qwen2",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NEOX, .ffn = HELIX_ARCH_FFN_SWIGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_WEIGHTS_PARSED,
            .supports_gguf = 1, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Code path present in src/gguf/qwen3.c (BDNA_ARCH_QWEN2); no local Qwen2 checkpoint validated in Helix 4.5."
        },
        {
            .id = "llama", .display_name = "Llama-Family Dense",
            .gguf_arch_key = "llama", .hf_model_type = "llama",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NORM, .ffn = HELIX_ARCH_FFN_SWIGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CPU_TESTED,
            .supports_gguf = 0, .supports_safetensors = 1,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Safetensors F32/BDQ8 CPU path implemented in src/model/model.c (SmolLM); GGUF adapter pending Milestone C."
        },
        {
            .id = "tinystories", .display_name = "TinyStories GPT-2",
            .gguf_arch_key = "gpt2", .hf_model_type = "gpt2",
            .attn = HELIX_ARCH_ATTN_MHA, .norm = HELIX_ARCH_NORM_LAYERNORM,
            .rope = HELIX_ARCH_ROPE_NORM, .ffn = HELIX_ARCH_FFN_GELU,
            .kv_kind = HELIX_ARCH_KV_STANDARD, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CPU_TESTED,
            .supports_gguf = 0, .supports_safetensors = 1,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Safetensors F32 / BDM1 byte-level GPT path in src/model/model.c."
        },
        {
            .id = "qwen3_moe", .display_name = "Qwen3 MoE",
            .gguf_arch_key = "qwen3moe", .hf_model_type = "qwen3_moe",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NEOX, .ffn = HELIX_ARCH_FFN_MOE_TOPK,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 1, .is_moe = 1,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CONFIG_DETECTED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_moe_map,
            .notes = "Registered descriptor only; MoE inference integration planned for Milestone E."
        },
        {
            .id = "deepseek_v2", .display_name = "DeepSeek-V2 / V3 (MLA+MoE)",
            .gguf_arch_key = "deepseek2", .hf_model_type = "deepseek_v3",
            .attn = HELIX_ARCH_ATTN_MLA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_MLA_DECOUPLED, .ffn = HELIX_ARCH_FFN_DEEPSEEK_MOE,
            .kv_kind = HELIX_ARCH_KV_MLA_LATENT, .has_qk_norm = 0, .is_moe = 1,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CONFIG_DETECTED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_moe_map,
            .notes = "Config detection only; requires MLA latent KV cache (Milestone D) and DeepSeekMoE (Milestone E)."
        },
        {
            .id = "mixtral", .display_name = "Mixtral MoE",
            .gguf_arch_key = "mixtral", .hf_model_type = "mixtral",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NORM, .ffn = HELIX_ARCH_FFN_MOE_TOPK,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 1,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CONFIG_DETECTED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_moe_map,
            .notes = "Registered descriptor only; MoE inference integration planned for Milestone E."
        },
        {
            .id = "gemma", .display_name = "Gemma Family",
            .gguf_arch_key = "gemma", .hf_model_type = "gemma2",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NEOX, .ffn = HELIX_ARCH_FFN_GEGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CONFIG_DETECTED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Registered descriptor only; adapter planned for Milestone C."
        },
        {
            .id = "mistral", .display_name = "Mistral Dense",
            .gguf_arch_key = "mistral", .hf_model_type = "mistral",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NORM, .ffn = HELIX_ARCH_FFN_SWIGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CONFIG_DETECTED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Registered descriptor only; adapter planned for Milestone C."
        },
        {
            .id = "phi", .display_name = "Phi-3 / Phi-4 Family",
            .gguf_arch_key = "phi3", .hf_model_type = "phi3",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NEOX, .ffn = HELIX_ARCH_FFN_SWIGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_CONFIG_DETECTED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Registered descriptor only; fused QKV/gate-up unpack planned for Milestone C."
        },
        {
            .id = "gpt_oss", .display_name = "GPT-OSS Style",
            .gguf_arch_key = "gpt-oss", .hf_model_type = "gpt_oss",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_YARN, .ffn = HELIX_ARCH_FFN_MOE_TOPK,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 1,
            .modalities = HELIX_MODALITY_TEXT,
            .max_stage = HELIX_SUPPORT_PLANNED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_moe_map,
            .notes = "Placeholder architecture descriptor; no loader or model tested."
        },
        {
            .id = "multimodal_ext", .display_name = "Multimodal Encoder Interface",
            .gguf_arch_key = "clip", .hf_model_type = "qwen2_vl",
            .attn = HELIX_ARCH_ATTN_GQA, .norm = HELIX_ARCH_NORM_RMSNORM,
            .rope = HELIX_ARCH_ROPE_NEOX, .ffn = HELIX_ARCH_FFN_SWIGLU,
            .kv_kind = HELIX_ARCH_KV_GQA_PAGED, .has_qk_norm = 0, .is_moe = 0,
            .modalities = HELIX_MODALITY_TEXT | HELIX_MODALITY_IMAGE |
                          HELIX_MODALITY_AUDIO | HELIX_MODALITY_VIDEO,
            .max_stage = HELIX_SUPPORT_PLANNED,
            .supports_gguf = 0, .supports_safetensors = 0,
            .supports_cpu_cont_batch = 0, .supports_vulkan_gpu = 0,
            .gguf_tensors = k_llama_map,
            .notes = "Extension interface marker only; multimodal encoders are not implemented."
        }
    };

    for (size_t i = 0; i < sizeof(builtins) / sizeof(builtins[0]); i++) {
        add_builtin(&builtins[i]);
    }
}

void helix_arch_registry_init(void) {
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    pthread_mutex_unlock(&g_arch_mu);
}

size_t helix_arch_count(void) {
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    size_t n = g_arch_count;
    pthread_mutex_unlock(&g_arch_mu);
    return n;
}

const helix_arch_plugin_t* helix_arch_at(size_t idx) {
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    const helix_arch_plugin_t* res = (idx < g_arch_count) ? &g_arch_plugins[idx] : NULL;
    pthread_mutex_unlock(&g_arch_mu);
    return res;
}

helix_status_t helix_arch_register(const helix_arch_plugin_t* plugin) {
    if (!plugin || !plugin->id[0] || !plugin->gguf_arch_key[0]) {
        return HELIX_ERR_INVALID;
    }
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    for (size_t i = 0; i < g_arch_count; i++) {
        if (strcmp(g_arch_plugins[i].id, plugin->id) == 0) {
            pthread_mutex_unlock(&g_arch_mu);
            return HELIX_ERR_BUSY;
        }
    }
    if (g_arch_count >= HELIX_MAX_ARCH_PLUGINS) {
        pthread_mutex_unlock(&g_arch_mu);
        return HELIX_ERR_NOMEM;
    }
    g_arch_plugins[g_arch_count++] = *plugin;
    pthread_mutex_unlock(&g_arch_mu);
    return HELIX_OK;
}

const helix_arch_plugin_t* helix_arch_find_by_id(const char* id) {
    if (!id || !id[0]) return NULL;
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    const helix_arch_plugin_t* res = NULL;
    for (size_t i = 0; i < g_arch_count; i++) {
        if (strcmp(g_arch_plugins[i].id, id) == 0) { res = &g_arch_plugins[i]; break; }
    }
    pthread_mutex_unlock(&g_arch_mu);
    return res;
}

const helix_arch_plugin_t* helix_arch_find_by_gguf(const char* gguf_arch) {
    if (!gguf_arch || !gguf_arch[0]) return NULL;
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    const helix_arch_plugin_t* res = NULL;
    for (size_t i = 0; i < g_arch_count; i++) {
        if (strcmp(g_arch_plugins[i].gguf_arch_key, gguf_arch) == 0) {
            res = &g_arch_plugins[i];
            break;
        }
    }
    pthread_mutex_unlock(&g_arch_mu);
    return res;
}

const helix_arch_plugin_t* helix_arch_find_by_hf_type(const char* hf_model_type) {
    if (!hf_model_type || !hf_model_type[0]) return NULL;
    pthread_mutex_lock(&g_arch_mu);
    init_locked();
    const helix_arch_plugin_t* res = NULL;
    for (size_t i = 0; i < g_arch_count; i++) {
        if (strcmp(g_arch_plugins[i].hf_model_type, hf_model_type) == 0) {
            res = &g_arch_plugins[i];
            break;
        }
    }
    if (!res) {
        if (strcmp(hf_model_type, "deepseek_v2") == 0) {
            res = NULL;
            for (size_t i = 0; i < g_arch_count; i++) {
                if (strcmp(g_arch_plugins[i].id, "deepseek_v2") == 0) { res = &g_arch_plugins[i]; break; }
            }
        } else if (strcmp(hf_model_type, "gemma") == 0 || strcmp(hf_model_type, "gemma3") == 0) {
            for (size_t i = 0; i < g_arch_count; i++) {
                if (strcmp(g_arch_plugins[i].id, "gemma") == 0) { res = &g_arch_plugins[i]; break; }
            }
        } else if (strcmp(hf_model_type, "phi4") == 0) {
            for (size_t i = 0; i < g_arch_count; i++) {
                if (strcmp(g_arch_plugins[i].id, "phi") == 0) { res = &g_arch_plugins[i]; break; }
            }
        }
    }
    pthread_mutex_unlock(&g_arch_mu);
    return res;
}

const char* helix_support_stage_name(helix_support_stage_t stage) {
    switch (stage) {
        case HELIX_SUPPORT_PLANNED:         return "planned";
        case HELIX_SUPPORT_CONFIG_DETECTED: return "config_detected";
        case HELIX_SUPPORT_WEIGHTS_PARSED:  return "weights_parsed";
        case HELIX_SUPPORT_MODEL_LOADED:    return "model_loaded";
        case HELIX_SUPPORT_CPU_TESTED:      return "cpu_tested";
        case HELIX_SUPPORT_GPU_TESTED:      return "gpu_tested";
        case HELIX_SUPPORT_DIST_TESTED:     return "distributed_tested";
        case HELIX_SUPPORT_PROD_SERVING:    return "production_serving_tested";
        default:                            return "unknown";
    }
}

const char* helix_arch_attn_name(helix_arch_attn_t attn) {
    switch (attn) {
        case HELIX_ARCH_ATTN_MHA:           return "MHA";
        case HELIX_ARCH_ATTN_GQA:           return "GQA";
        case HELIX_ARCH_ATTN_MQA:           return "MQA";
        case HELIX_ARCH_ATTN_MLA:           return "MLA";
        case HELIX_ARCH_ATTN_LINEAR_HYBRID: return "linear_hybrid";
        default:                            return "unknown";
    }
}

const char* helix_arch_ffn_name(helix_arch_ffn_t ffn) {
    switch (ffn) {
        case HELIX_ARCH_FFN_GELU:         return "GELU";
        case HELIX_ARCH_FFN_SWIGLU:       return "SwiGLU";
        case HELIX_ARCH_FFN_GEGLU:        return "GeGLU";
        case HELIX_ARCH_FFN_MOE_TOPK:     return "MoE-TopK";
        case HELIX_ARCH_FFN_DEEPSEEK_MOE: return "DeepSeekMoE";
        default:                          return "unknown";
    }
}

const char* helix_arch_kv_name(helix_arch_kv_t kv) {
    switch (kv) {
        case HELIX_ARCH_KV_STANDARD:        return "standard";
        case HELIX_ARCH_KV_GQA_PAGED:       return "gqa_paged";
        case HELIX_ARCH_KV_MLA_LATENT:      return "mla_latent";
        case HELIX_ARCH_KV_RECURRENT_STATE: return "recurrent_state";
        default:                            return "unknown";
    }
}

helix_status_t helix_arch_detect_gguf(const bdna_gguf_t* gguf,
                                      const helix_arch_plugin_t** out_plugin,
                                      char* out_raw_arch, size_t raw_cap) {
    if (!gguf) return HELIX_ERR_INVALID;
    if (out_plugin) *out_plugin = NULL;
    if (out_raw_arch && raw_cap) out_raw_arch[0] = '\0';

    const bdna_gguf_kv_t* kv = bdna_gguf_find_kv(gguf, "general.architecture");
    if (!kv || kv->type != BDNA_GGUF_TYPE_STRING || kv->value_size < 8) {
        return HELIX_ERR_CORRUPT;
    }
    if (kv->value_offset + 8 > gguf->file_size) return HELIX_ERR_CORRUPT;
    uint64_t slen = 0;
    memcpy(&slen, gguf->map + kv->value_offset, sizeof(slen));
    if (slen == 0 || slen > 63 || kv->value_offset + 8 + slen > gguf->file_size) {
        return HELIX_ERR_CORRUPT;
    }
    char arch[64];
    memcpy(arch, gguf->map + kv->value_offset + 8, (size_t)slen);
    arch[slen] = '\0';
    if (out_raw_arch && raw_cap) {
        snprintf(out_raw_arch, raw_cap, "%s", arch);
    }
    const helix_arch_plugin_t* p = helix_arch_find_by_gguf(arch);
    if (out_plugin) *out_plugin = p;
    return p ? HELIX_OK : HELIX_ERR_UNSUPPORTED;
}

/* Minimal strict JSON key extractor for top-level scalar fields in config.json. */
static const char* find_json_key_val(const char* json, size_t len, const char* key) {
    size_t klen = strlen(key);
    int depth = 0;
    int in_str = 0;
    for (size_t i = 0; i < len; i++) {
        char c = json[i];
        if (in_str) {
            if (c == '\\' && i + 1 < len) { i++; continue; }
            if (c == '"') in_str = 0;
            continue;
        }
        if (c == '{' || c == '[') { depth++; continue; }
        if (c == '}' || c == ']') { depth--; continue; }
        if (c == '"' && depth == 1) {
            size_t start = i + 1;
            size_t j = start;
            while (j < len && json[j] != '"') {
                if (json[j] == '\\' && j + 1 < len) j++;
                j++;
            }
            if (j < len && (j - start) == klen && memcmp(json + start, key, klen) == 0) {
                j++;
                while (j < len && isspace((unsigned char)json[j])) j++;
                if (j < len && json[j] == ':') {
                    j++;
                    while (j < len && isspace((unsigned char)json[j])) j++;
                    return json + j;
                }
            }
            i = j;
        }
    }
    return NULL;
}

static int json_extract_str(const char* json, size_t len, const char* key, char* out, size_t cap) {
    const char* v = find_json_key_val(json, len, key);
    if (!v || (size_t)(v - json) >= len || *v != '"') return 0;
    v++;
    size_t rem = len - (size_t)(v - json);
    size_t n = 0;
    while (n < rem && v[n] != '"') {
        if (v[n] == '\\' || (unsigned char)v[n] < 0x20) return 0;
        n++;
    }
    if (n >= rem || n >= cap) return 0;
    memcpy(out, v, n);
    out[n] = '\0';
    return 1;
}

static int json_extract_int(const char* json, size_t len, const char* key, int* out) {
    const char* v = find_json_key_val(json, len, key);
    if (!v || (size_t)(v - json) >= len) return 0;
    char buf[32];
    size_t rem = len - (size_t)(v - json);
    size_t n = 0;
    if (rem > 0 && v[0] == '-') buf[n++] = '-';
    while (n < rem && n < sizeof(buf) - 1 && isdigit((unsigned char)v[n])) {
        buf[n] = v[n];
        n++;
    }
    if (n == 0 || (n == 1 && buf[0] == '-')) return 0;
    buf[n] = '\0';
    errno = 0;
    char* end = NULL;
    long val = strtol(buf, &end, 10);
    if (errno != 0 || end == buf || val < -1 || val > 100000000L) return 0;
    *out = (int)val;
    return 1;
}

static int json_extract_f32(const char* json, size_t len, const char* key, float* out) {
    const char* v = find_json_key_val(json, len, key);
    if (!v || (size_t)(v - json) >= len) return 0;
    char buf[48];
    size_t rem = len - (size_t)(v - json);
    size_t n = 0;
    while (n < rem && n < sizeof(buf) - 1 &&
           (isdigit((unsigned char)v[n]) || v[n] == '.' || v[n] == '-' ||
            v[n] == '+' || v[n] == 'e' || v[n] == 'E')) {
        buf[n] = v[n];
        n++;
    }
    if (n == 0) return 0;
    buf[n] = '\0';
    errno = 0;
    char* end = NULL;
    float val = strtof(buf, &end);
    if (errno != 0 || end == buf) return 0;
    *out = val;
    return 1;
}

static int json_extract_bool(const char* json, size_t len, const char* key, int* out) {
    const char* v = find_json_key_val(json, len, key);
    if (!v) return 0;
    size_t rem = len - (size_t)(v - json);
    if (rem >= 4 && memcmp(v, "true", 4) == 0) { *out = 1; return 1; }
    if (rem >= 5 && memcmp(v, "false", 5) == 0) { *out = 0; return 1; }
    return 0;
}

helix_status_t helix_arch_parse_hf_config_json(const char* json, size_t len,
                                               helix_parsed_model_cfg_t* out,
                                               const helix_arch_plugin_t** out_plugin,
                                               char* err, size_t err_cap) {
    if (!json || len == 0 || !out) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments");
        return HELIX_ERR_INVALID;
    }
    size_t i = 0;
    while (i < len && isspace((unsigned char)json[i])) i++;
    if (i >= len || json[i] != '{') {
        if (err && err_cap) snprintf(err, err_cap, "config.json must start with '{'");
        return HELIX_ERR_CORRUPT;
    }
    memset(out, 0, sizeof(*out));
    if (out_plugin) *out_plugin = NULL;

    if (!json_extract_str(json, len, "model_type", out->model_type, sizeof(out->model_type))) {
        if (err && err_cap) snprintf(err, err_cap, "missing required string field 'model_type'");
        return HELIX_ERR_CORRUPT;
    }
    json_extract_int(json, len, "num_hidden_layers", &out->n_layers);
    json_extract_int(json, len, "hidden_size", &out->hidden_size);
    json_extract_int(json, len, "intermediate_size", &out->intermediate_size);
    json_extract_int(json, len, "num_attention_heads", &out->n_heads);
    json_extract_int(json, len, "num_key_value_heads", &out->n_kv_heads);
    json_extract_int(json, len, "head_dim", &out->head_dim);
    json_extract_int(json, len, "vocab_size", &out->vocab_size);
    json_extract_int(json, len, "max_position_embeddings", &out->max_position_embeddings);
    if (!json_extract_int(json, len, "num_local_experts", &out->n_experts)) {
        json_extract_int(json, len, "n_routed_experts", &out->n_experts);
    }
    json_extract_int(json, len, "num_experts_per_tok", &out->n_experts_per_tok);
    json_extract_int(json, len, "n_shared_experts", &out->n_shared_experts);
    json_extract_int(json, len, "kv_lora_rank", &out->kv_lora_rank);
    json_extract_int(json, len, "q_lora_rank", &out->q_lora_rank);
    json_extract_f32(json, len, "rms_norm_eps", &out->rms_norm_eps);
    json_extract_f32(json, len, "rope_theta", &out->rope_theta);
    json_extract_bool(json, len, "tie_word_embeddings", &out->tied_embeddings);

    if (out->n_kv_heads == 0 && out->n_heads > 0) out->n_kv_heads = out->n_heads;
    if (out->head_dim == 0 && out->hidden_size > 0 && out->n_heads > 0) {
        out->head_dim = out->hidden_size / out->n_heads;
    }

    const helix_arch_plugin_t* p = helix_arch_find_by_hf_type(out->model_type);
    if (p) {
        snprintf(out->arch_id, sizeof(out->arch_id), "%s", p->id);
        if (out_plugin) *out_plugin = p;
        return HELIX_OK;
    }
    if (err && err_cap) {
        snprintf(err, err_cap, "unregistered model_type '%s'", out->model_type);
    }
    return HELIX_ERR_UNSUPPORTED;
}
