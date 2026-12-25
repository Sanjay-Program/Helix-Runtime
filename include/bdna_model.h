#ifndef BDNA_MODEL_H
#define BDNA_MODEL_H

#include "bdna.h"
#include "bdna_tensor.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bdna_model bdna_model_t;
typedef struct bdna_context bdna_context_t;
typedef struct bdna_model_tokenizer bdna_model_tokenizer_t;

typedef struct {
    char architecture[64];
    char weight_format[32];
    int vocabulary_size;
    int hidden_size;
    int intermediate_size;
    int num_hidden_layers;
    int num_attention_heads;
    int num_key_value_heads;
    int head_dim;
    int context_length;
    int bos_token_id;
    int eos_token_id;
    int pad_token_id;
    float rms_norm_eps;
    float rope_theta;
    /* Upper bound for weights, KV-cache storage, and conservative scratch. */
    uint64_t memory_limit_bytes;
    int tie_word_embeddings;
} bdna_model_config_t;

typedef struct {
    float temperature;
    int top_k;
    float top_p;
    int max_new_tokens;
    unsigned int seed;
} bdna_generation_config_t;

typedef struct {
    /* Tensor payload, including Q8 row scales; excludes allocator overhead. */
    uint64_t weight_bytes;
    /* Model object, tensor descriptors, and tensor-name bytes. */
    uint64_t metadata_bytes;
    uint64_t kv_cache_bytes;
    uint64_t scratch_bytes;
    uint64_t total_requested_bytes;
    size_t allocation_count;
    size_t weight_count;
    int quantized;
} bdna_model_memory_stats_t;

typedef struct {
    /* Zero uses the model's configured maximum. */
    size_t max_context_tokens;
    /* Zero uses the model's configured memory limit for this context. */
    size_t memory_limit_bytes;
    uint64_t random_seed;
    int enable_sampling;
} bdna_context_config_t;

typedef struct {
    uint64_t kv_cache_bytes;
    uint64_t scratch_bytes;
    /* Includes the context object and its requested private allocations. */
    uint64_t total_requested_bytes;
    uint64_t memory_limit_bytes;
    size_t max_context_tokens;
    size_t allocation_count;
} bdna_context_memory_stats_t;

/* Exact adapter configuration for holland202/tiny-stories-1m at c98f8cb. */
bdna_status_t bdna_model_config_tinystories_byte_gpt(bdna_model_config_t* config);
bdna_status_t bdna_model_config_init(bdna_model_config_t* config);
bdna_status_t bdna_model_config_load(const char* path, bdna_model_config_t* config);
bdna_status_t bdna_model_config_validate(const bdna_model_config_t* config);

bdna_model_tokenizer_t* bdna_model_tokenizer_load(const char* path);
/* Loads a Hugging Face byte-level BPE tokenizer.json with PCRE2 support. */
bdna_model_tokenizer_t* bdna_model_tokenizer_load_huggingface(const char* path);
bdna_model_tokenizer_t* bdna_model_tokenizer_byte_level_create(void);
void bdna_model_tokenizer_destroy(bdna_model_tokenizer_t* tokenizer);
bdna_status_t bdna_model_tokenizer_encode(const bdna_model_tokenizer_t* tokenizer,
                                           const char* text, int* output,
                                           size_t output_capacity, size_t* output_count);
bdna_status_t bdna_model_tokenizer_decode(const bdna_model_tokenizer_t* tokenizer,
                                           const int* tokens, size_t token_count,
                                           char** output);
bdna_status_t bdna_model_tokenizer_decode_bytes(const bdna_model_tokenizer_t* tokenizer,
                                                 const int* tokens, size_t token_count,
                                                 uint8_t** output, size_t* output_size);
void bdna_model_string_free(char* string);

bdna_model_t* bdna_native_model_load(const char* weights_path,
                                     const bdna_model_config_t* config);
/* Supports this adapter's F32 tensors; the complete validated model is model-owned. */
bdna_model_t* bdna_native_model_load_safetensors(
    const char* weights_path, const bdna_model_config_t* config);
/* Extended loader reports a status and optional caller-owned diagnostic buffer. */
bdna_status_t bdna_native_model_load_safetensors_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity);
/* Quantizes Llama matrix weights to symmetric per-output-channel INT8. */
bdna_status_t bdna_native_model_load_safetensors_q8_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity);
/* Loads a versioned BDQ8 row-wise checkpoint using the supplied config. */
bdna_status_t bdna_native_model_load_q8_ex(
    const char* weights_path, const bdna_model_config_t* config,
    bdna_model_t** model_out, char* error_message, size_t error_capacity);
/* Writes the versioned BDQ8 row-wise format. */
bdna_status_t bdna_model_save_q8(const bdna_model_t* model,
                                 const char* weights_path);
/* Releases model-owned weights, KV-cache storage, and scratch buffers. */
void bdna_model_destroy(bdna_model_t* model);
bdna_status_t bdna_model_validate(const bdna_model_t* model);
bdna_status_t bdna_model_get_memory_stats(
    const bdna_model_t* model, bdna_model_memory_stats_t* stats);
/* Reports shared model weights/metadata without the legacy default context. */
bdna_status_t bdna_model_get_shared_memory_stats(
    const bdna_model_t* model, bdna_model_memory_stats_t* stats);
/* Legacy calls below use the model's default context; serialize access to it. */
bdna_status_t bdna_model_reset(bdna_model_t* model);
/* Prefill appends tokens; reset the model before starting an unrelated prompt. */
bdna_status_t bdna_model_prefill(bdna_model_t* model, const int* token_ids,
                                 size_t token_count);
bdna_status_t bdna_model_decode(bdna_model_t* model, int input_token_id,
                                int* output_token_id);
bdna_status_t bdna_model_get_logits(const bdna_model_t* model, float* output,
                                   size_t output_capacity);
bdna_status_t bdna_model_generate(bdna_model_t* model,
                                  const bdna_model_tokenizer_t* tokenizer,
                                  const int* prompt_ids, size_t prompt_count,
                                  const bdna_generation_config_t* generation,
                                  int* output_ids, size_t output_capacity,
                                  size_t* output_count);

/* Contexts share immutable model data but own all inference state. */
bdna_status_t bdna_context_config_init(bdna_context_config_t* config);
bdna_status_t bdna_context_create(
    bdna_model_t* model, const bdna_context_config_t* config,
    bdna_context_t** out_context);
bdna_status_t bdna_context_reset(bdna_context_t* context);
bdna_status_t bdna_context_destroy(bdna_context_t* context);
bdna_status_t bdna_context_prefill(bdna_context_t* context,
                                   const int* token_ids, size_t token_count);
/* Returns one token from current logits and advances that context's cache. */
bdna_status_t bdna_context_decode(bdna_context_t* context, int* output_token_id);
bdna_status_t bdna_context_get_logits(const bdna_context_t* context,
                                      float* output, size_t output_capacity);
bdna_status_t bdna_context_get_memory_stats(
    const bdna_context_t* context, bdna_context_memory_stats_t* stats);

#ifdef __cplusplus
}
#endif

#endif
