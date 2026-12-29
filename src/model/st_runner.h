#ifndef HELIX_ST_RUNNER_H
#define HELIX_ST_RUNNER_H

#include "../arch/arch_registry.h"
#include "../format/model_format.h"
#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_st_model helix_st_model_t;

/* Loads a real single-file or sharded Safetensors checkpoint together with its
 * Hugging Face config.json. Supports architectures: "llama", "mistral", "qwen3".
 * Supports F32, F16, and BF16 mmap'd weights without copying full weights to RAM. */
helix_status_t helix_st_load(const char* weights_or_index_path,
                             const char* config_json_path,
                             int max_ctx,
                             helix_st_model_t** out,
                             char* err, size_t err_cap);
void helix_st_destroy(helix_st_model_t* m);
void helix_st_reset(helix_st_model_t* m);

const helix_parsed_model_cfg_t* helix_st_cfg(const helix_st_model_t* m);
const helix_arch_plugin_t* helix_st_arch(const helix_st_model_t* m);
int helix_st_pos(const helix_st_model_t* m);
int helix_st_missing_tensors(const helix_st_model_t* m);

/* Executes one autoregressive step at position `pos`, storing K/V in cache.
 * Returns pointer to internal logits buffer of length `vocab_size`. */
helix_status_t helix_st_forward(helix_st_model_t* m, int token_id, int pos,
                                const float** out_logits);

/* Runs greedy multi-token generation starting after prompt tokens. */
helix_status_t helix_st_generate_greedy(helix_st_model_t* m,
                                        const int* prompt_ids, size_t n_prompt,
                                        int max_new, int* out_tokens, size_t* out_n);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_ST_RUNNER_H */
