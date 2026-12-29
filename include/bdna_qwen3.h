#ifndef BDNA_QWEN3_H
#define BDNA_QWEN3_H

#include "bdna_gguf.h"
#include "bdna_qwen_quant.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bdna_qwen3_tokenizer bdna_qwen3_tokenizer_t;
typedef struct bdna_qwen3_model bdna_qwen3_model_t;
typedef struct bdna_qwen3_seq bdna_qwen3_seq_t;

typedef struct {
    bdna_qwen3_seq_t* seq; /* owning isolated sequence handle */
    int token_id;          /* input token ID for this sequence */
    int pos;               /* sequence position (>= 0, < active_context_length) */
    int want_logits;       /* 1 to compute LM-head logits for this item */
} bdna_qwen3_batch_item_t;

typedef enum {
    BDNA_KV_F32 = 0,
    BDNA_KV_F16 = 1
} bdna_kv_type_t;

typedef enum {
    BDNA_ATTN_STANDARD = 0,
    BDNA_ATTN_ONLINE   = 1
} bdna_attn_mode_t;

typedef enum {
    BDNA_ARCH_UNKNOWN = 0,
    BDNA_ARCH_QWEN3   = 1,
    BDNA_ARCH_QWEN2   = 2
} bdna_arch_id_t;

typedef enum {
    BDNA_GPU_OFF    = 0, /* pure CPU (default) */
    BDNA_GPU_VULKAN = 1, /* offload ALL supported Q4_K/Q6_K/Q8_0 projections to Vulkan GPU */
    BDNA_GPU_HYBRID = 2  /* hybrid scheduler: large projections/prefill/LM-head GPU, small ops CPU */
} bdna_gpu_mode_t;

typedef struct {
    int n_layers;
    int hidden_size;
    int intermediate_size;
    int n_heads;
    int n_kv_heads;
    int head_dim;
    int q_dim;
    int kv_dim;
    int vocab_size;
    int model_context_length;
    int active_context_length;
    int bos_token_id;
    int eos_token_id;
    int pad_token_id;
    float rms_norm_eps;
    float rope_theta;
    int tied_embeddings;
    bdna_kv_type_t kv_type;
    bdna_arch_id_t arch_id;
    int has_qk_norm;
} bdna_qwen3_config_t;

typedef struct {
    int ctx_size;                    /* 0 -> default 2048 */
    int n_threads;                   /* 0 -> default 2 */
    int batch_size;                  /* 0 -> default 16 (prefill batch chunk) */
    uint64_t memory_limit_mb;        /* 0 -> unlimited */
    int force_scalar;                /* legacy shortcut -> BDNA_QKERNEL_SCALAR */
    int disable_repack;              /* 1 -> mmap direct (no p16 repacking) */
    bdna_qkernel_mode_t kernel_mode; /* AUTO / SCALAR / AVX2_F32 / AVX2_I8 / VNNI */
    bdna_kv_type_t kv_type;          /* BDNA_KV_F32 or BDNA_KV_F16 */
    bdna_attn_mode_t attn_mode;      /* BDNA_ATTN_STANDARD or BDNA_ATTN_ONLINE */
    bdna_gpu_mode_t gpu_mode;        /* BDNA_GPU_OFF / VULKAN / HYBRID (Helix 4.5) */
    uint64_t gpu_min_work;           /* hybrid threshold rows*n_tok (0 -> default 65536) */
} bdna_qwen3_load_opts_t;

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    int max_tokens;
    uint64_t seed;
} bdna_qwen3_sample_opts_t;

typedef struct {
    uint64_t kv_cache_bytes;       /* reserved bytes at active_context_length */
    uint64_t scratch_bytes;
    uint64_t rope_bytes;
    uint64_t total_alloc_bytes;
    size_t model_file_bytes;
    size_t n_threads;
    int ctx_size;
    int batch_size;
    bdna_kv_type_t kv_type;
    bdna_qkernel_mode_t active_kernel;
    uint64_t kv_allocated_bytes;   /* currently committed bytes (dynamic KV) */
    uint64_t repack_bytes;         /* p16 repacked buffer bytes */
    uint64_t os_mem_avail_bytes;   /* /proc/meminfo MemAvailable at load */
    int kv_cap_tokens;             /* current dynamic KV capacity in tokens */
    int tied_embeddings;
    char arch_name[16];
} bdna_qwen3_mem_stats_t;

const char* bdna_qwen3_arch_name(bdna_arch_id_t arch_id);
uint64_t bdna_os_mem_available_bytes(void);
bdna_status_t bdna_qwen3_estimate_memory(const bdna_gguf_t* gguf,
                                         int ctx_size, int n_threads,
                                         int batch_size, bdna_kv_type_t kv_type,
                                         bdna_qwen3_mem_stats_t* out,
                                         char* err, size_t err_cap);

/* Tokenizer loaded directly from tokenizer.ggml.* GGUF metadata. */
bdna_status_t bdna_qwen3_tokenizer_load(const bdna_gguf_t* gguf,
                                        bdna_qwen3_tokenizer_t** out,
                                        char* err, size_t err_cap);
void bdna_qwen3_tokenizer_destroy(bdna_qwen3_tokenizer_t* tok);
int bdna_qwen3_tokenizer_vocab_size(const bdna_qwen3_tokenizer_t* tok);
int bdna_qwen3_tokenizer_eos_id(const bdna_qwen3_tokenizer_t* tok);
int bdna_qwen3_tokenizer_im_end_id(const bdna_qwen3_tokenizer_t* tok);
int bdna_qwen3_tokenizer_is_special_stop(const bdna_qwen3_tokenizer_t* tok, int id);
bdna_status_t bdna_qwen3_tokenizer_encode(const bdna_qwen3_tokenizer_t* tok,
                                          const char* text, int parse_special,
                                          int* out_ids, size_t cap, size_t* out_n);
bdna_status_t bdna_qwen3_tokenizer_decode_piece(const bdna_qwen3_tokenizer_t* tok,
                                                int token_id, char* out,
                                                size_t cap, size_t* out_len);
bdna_status_t bdna_qwen3_tokenizer_decode(const bdna_qwen3_tokenizer_t* tok,
                                          const int* ids, size_t n,
                                          char* out, size_t cap, size_t* out_len);

/* Model lifecycle */
bdna_status_t bdna_qwen3_load(const char* gguf_path,
                              const bdna_qwen3_load_opts_t* opts,
                              bdna_qwen3_model_t** out,
                              char* err, size_t err_cap);
void bdna_qwen3_destroy(bdna_qwen3_model_t* model);
const bdna_qwen3_config_t* bdna_qwen3_config(const bdna_qwen3_model_t* model);
const bdna_qwen3_tokenizer_t* bdna_qwen3_tokenizer(const bdna_qwen3_model_t* model);
void bdna_qwen3_mem_stats(const bdna_qwen3_model_t* model,
                          bdna_qwen3_mem_stats_t* stats);
void bdna_qwen3_gpu_stats(const bdna_qwen3_model_t* model,
                          int* out_active, const char** out_device,
                          uint64_t* out_ops, double* out_dispatch_ms,
                          double* out_xfer_ms, uint64_t* out_persist_bytes,
                          uint64_t* out_cpu_ops);

/* Helix 5.0 Milestone B.2: Detailed GPU + planner + memory-manager telemetry. */
typedef struct {
    int active;
    int dev_lost;
    const char* device_name;
    uint64_t ops;
    uint64_t submits;
    uint64_t fences;
    uint64_t cpu_fallback_ops;
    uint64_t planner_gpu_choices;
    uint64_t planner_cpu_choices;
    uint64_t upload_bytes;
    uint64_t download_bytes;
    uint64_t alloc_count;
    uint64_t persist_bytes;
    uint64_t dedicated_vram_bytes;
    uint64_t shared_heap_bytes;
    uint64_t mem_mgr_persist_used;
    uint64_t mem_mgr_host_used;
    double dispatch_ms;
    double xfer_ms;
    int ext_mem_host;
    int ext_mem_budget;
    int ext_push_desc;
    int ext_timeline_sem;
} bdna_qwen3_gpu_stats_v2_t;

void bdna_qwen3_gpu_stats_v2(const bdna_qwen3_model_t* model, bdna_qwen3_gpu_stats_v2_t* out);
void bdna_qwen3_inject_gpu_fault(bdna_qwen3_model_t* model); /* test-only fault injection */

/* Inference */
void bdna_qwen3_reset(bdna_qwen3_model_t* model);
int bdna_qwen3_pos(const bdna_qwen3_model_t* model);
void bdna_qwen3_set_pos(bdna_qwen3_model_t* model, int pos);
bdna_status_t bdna_qwen3_forward(bdna_qwen3_model_t* model, int token_id,
                                 int pos, const float** out_logits);
bdna_status_t bdna_qwen3_prefill(bdna_qwen3_model_t* model,
                                 const int* token_ids, size_t count,
                                 const float** out_logits);
/* Batched prefill returning logits for ALL `count` tokens into out_logits_batch
 * (size count * vocab_size floats). Used for lossless n-gram speculative verify. */
bdna_status_t bdna_qwen3_prefill_logits(bdna_qwen3_model_t* model,
                                        const int* token_ids, size_t count,
                                        float* out_logits_batch);

/* Multi-sequence continuous batching API (Helix 4.3).
 * Each sequence owns an independent, zero-on-free KV cache while sharing
 * read-only model weights and p16 GEMM passes across all active sequences. */
bdna_status_t bdna_qwen3_seq_create(bdna_qwen3_model_t* model,
                                    uint64_t tenant_id, uint64_t req_id,
                                    int max_ctx, bdna_qwen3_seq_t** out_seq);
void bdna_qwen3_seq_destroy(bdna_qwen3_seq_t* seq);
void bdna_qwen3_seq_reset(bdna_qwen3_seq_t* seq);
int bdna_qwen3_seq_pos(const bdna_qwen3_seq_t* seq);
uint64_t bdna_qwen3_seq_kv_bytes(const bdna_qwen3_seq_t* seq);
int bdna_qwen3_model_batch_size(const bdna_qwen3_model_t* model);
/* Runs one mixed prefill+decode iteration across multiple independent sequences.
 * `out_logits_batch` must hold (count of items with want_logits != 0) * vocab_size
 * floats, packed in ascending order of those items. */
bdna_status_t bdna_qwen3_step_batch(bdna_qwen3_model_t* model,
                                    const bdna_qwen3_batch_item_t* items,
                                    size_t n_items,
                                    float* out_logits_batch);

int bdna_qwen3_sample(const float* logits, int vocab_size,
                      const bdna_qwen3_sample_opts_t* opts,
                      uint64_t* rng_state);

#ifdef __cplusplus
}
#endif

#endif /* BDNA_QWEN3_H */
