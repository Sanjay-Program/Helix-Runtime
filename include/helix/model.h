#ifndef HELIX_MODEL_H
#define HELIX_MODEL_H

#include "version.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_model helix_model_t;

typedef enum {
    HELIX_KV_F32 = 0,
    HELIX_KV_F16 = 1
} helix_kv_type_t;

typedef enum {
    HELIX_ATTN_STANDARD = 0,
    HELIX_ATTN_ONLINE   = 1
} helix_attn_mode_t;

typedef enum {
    HELIX_BACKEND_AUTO        = 0,
    HELIX_BACKEND_SCALAR      = 1,
    HELIX_BACKEND_AVX2_F32    = 2,
    HELIX_BACKEND_AVX2_I8     = 3,
    HELIX_BACKEND_AVX512_VNNI = 4,
    HELIX_BACKEND_ARM_NEON    = 5,
    HELIX_BACKEND_ARM_SVE     = 6
} helix_backend_t;

typedef struct {
    int ctx_size;              /* 0 -> default 2048 */
    int n_threads;             /* 0 -> default 2 */
    int batch_size;            /* 0 -> default 32 */
    uint64_t memory_limit_mb;  /* 0 -> unlimited */
    int disable_repack;        /* 1 -> direct mmap weights */
    helix_backend_t backend;   /* AUTO / SCALAR / AVX2 / VNNI */
    helix_kv_type_t kv_type;   /* F16 (default) or F32 */
    helix_attn_mode_t attn_mode;
} helix_load_opts_t;

typedef struct {
    char arch[16];
    int n_layers;
    int hidden_size;
    int intermediate_size;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int model_context_length;
    int active_context_length;
    int tied_embeddings;
    int eos_token_id;
    int im_end_token_id;
    uint64_t file_size_bytes;
} helix_model_info_t;

typedef struct {
    uint64_t kv_reserved_bytes;
    uint64_t kv_allocated_bytes;
    uint64_t scratch_bytes;
    uint64_t repack_bytes;
    uint64_t rope_bytes;
    uint64_t total_alloc_bytes;
    uint64_t model_file_bytes;
    uint64_t os_mem_avail_bytes;
    int kv_cap_tokens;
    int ctx_size;
    int batch_size;
    size_t n_threads;
    helix_kv_type_t kv_type;
    helix_backend_t active_backend;
} helix_mem_stats_t;

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MODEL_H */
