#ifndef BDNA_MODEL_H
#define BDNA_MODEL_H

#include "bdna.h"
#include "bdna_tensor.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bdna_model bdna_model_t;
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
    /* Upper bound for loaded F32 weights, KV-cache storage, and model scratch. */
    uint64_t memory_limit_bytes;
} bdna_model_config_t;

typedef struct {
    float temperature;
    int top_k;
    float top_p;
    int max_new_tokens;
    unsigned int seed;
} bdna_generation_config_t;

/* Exact adapter configuration for holland202/tiny-stories-1m at c98f8cb. */
bdna_status_t bdna_model_config_tinystories_byte_gpt(bdna_model_config_t* config);
bdna_status_t bdna_model_config_init(bdna_model_config_t* config);
bdna_status_t bdna_model_config_load(const char* path, bdna_model_config_t* config);
bdna_status_t bdna_model_config_validate(const bdna_model_config_t* config);

bdna_model_tokenizer_t* bdna_model_tokenizer_load(const char* path);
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
/* Releases model-owned weights, KV-cache storage, and scratch buffers. */
void bdna_model_destroy(bdna_model_t* model);
bdna_status_t bdna_model_validate(const bdna_model_t* model);
/* Models own a mutable inference/KV context; serialize access to each instance. */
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

#ifdef __cplusplus
}
#endif

#endif
