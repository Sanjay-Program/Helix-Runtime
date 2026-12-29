#ifndef HELIX_RUNTIME_H
#define HELIX_RUNTIME_H

#include "model.h"
#include "version.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_runtime helix_runtime_t;
typedef struct helix_ctx helix_ctx_t;

typedef enum {
    HELIX_OK              = 0,
    HELIX_ERR_INVALID     = -1,
    HELIX_ERR_NOMEM       = -2,
    HELIX_ERR_IO          = -3,
    HELIX_ERR_CORRUPT     = -4,
    HELIX_ERR_UNSUPPORTED = -5,
    HELIX_ERR_CANCELLED   = -6,
    HELIX_ERR_BUSY        = -7,
    HELIX_ERR_OVERFLOW    = -8
} helix_status_t;

typedef struct {
    _Atomic int cancelled;
} helix_cancel_token_t;

typedef struct {
    char arch[16];          /* "x86_64", "aarch64", "generic" */
    char simd_summary[128];
    int has_avx2;
    int has_fma;
    int has_f16c;
    int has_avx512f;
    int has_avx512_vnni;
    int has_arm_neon;
    int has_arm_sve;
    int n_cpus;
    helix_backend_t recommended_backend;
} helix_cpu_caps_t;

typedef struct {
    helix_backend_t id;
    const char* name;
    int available;
    int is_reference;
} helix_backend_desc_t;

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    int max_tokens;
    uint64_t seed;
} helix_sample_opts_t;

/* Version & error helpers */
const char* helix_strerror(helix_status_t status);
void helix_cpu_detect(helix_cpu_caps_t* out);
size_t helix_backend_list(const helix_backend_desc_t** out_list);
const char* helix_backend_name(helix_backend_t backend);

/* Cancellation token */
void helix_cancel_init(helix_cancel_token_t* tok);
void helix_cancel_set(helix_cancel_token_t* tok);
int helix_cancel_is_set(const helix_cancel_token_t* tok);

/* Runtime lifecycle */
helix_status_t helix_runtime_create(helix_runtime_t** out, char* err, size_t err_cap);
void helix_runtime_destroy(helix_runtime_t* rt);
const char* helix_runtime_last_error(const helix_runtime_t* rt);

/* Model lifecycle (atomic refcounting prevents unloading while contexts are active) */
helix_status_t helix_model_load(helix_runtime_t* rt, const char* gguf_path,
                                const helix_load_opts_t* opts,
                                helix_model_t** out, char* err, size_t err_cap);
helix_status_t helix_model_unload(helix_model_t* model);
helix_status_t helix_model_info(const helix_model_t* model, helix_model_info_t* out);
helix_status_t helix_model_mem_stats(const helix_model_t* model, helix_mem_stats_t* out);
int helix_model_refcount(const helix_model_t* model);

/* Tokenization & detokenization */
helix_status_t helix_tokenize(const helix_model_t* model, const char* text,
                              int parse_special, int* out_ids, size_t cap,
                              size_t* out_n);
helix_status_t helix_detokenize_piece(const helix_model_t* model, int token_id,
                                      char* out, size_t cap, size_t* out_len);
int helix_is_stop_token(const helix_model_t* model, int token_id);

/* Execution context (per-request logical handle; serialized on shared model weights) */
helix_status_t helix_ctx_create(helix_model_t* model, helix_ctx_t** out);
void helix_ctx_destroy(helix_ctx_t* ctx);
void helix_ctx_reset(helix_ctx_t* ctx);
int helix_ctx_pos(const helix_ctx_t* ctx);

/* Prefill, decode, sampling */
helix_status_t helix_prefill(helix_ctx_t* ctx, const int* token_ids, size_t count,
                             const helix_cancel_token_t* cancel,
                             const float** out_logits);
helix_status_t helix_decode(helix_ctx_t* ctx, int token_id, int pos,
                            const helix_cancel_token_t* cancel,
                            const float** out_logits);
int helix_sample(const float* logits, int vocab_size,
                 const helix_sample_opts_t* opts, uint64_t* rng_state);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_RUNTIME_H */
