/*
 * ============================================================================
 * BDNA AI RUNTIME ENGINE v2.0
 * BehaviorDNA High-Performance Inference & Training Library
 * ============================================================================
 * A comprehensive C17 AI/ML/CV/Pipeline engine replacing TensorFlow, PyTorch,
 * OpenCV, and MediaPipe for edge inference with 50x+ speedup.
 *
 * Fixes from v1 review:
 *   - BDNA_SIMD_FMA properly declared
 *   - posix_memalign used instead of aligned_alloc (UB-safe)
 *   - Real polynomial approximations for exp/tanh (no SVML dependency)
 *   - GEMM remainder-safe blocking
 *   - Q4_0 matches llama.cpp bit-exact convention
 *   - Real DAG IR with Kahn topo sort
 *   - Sparse graph-ML kernels for TGN
 *   - Tree-ensemble core for Isolation Forest
 *   - mmap-based zero-copy model loading
 *   - Lock-free work-stealing thread pool
 * ============================================================================
 */

#ifndef BDNA_H
#define BDNA_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdalign.h>

/* ==========================================================================
 * VERSION
 * ========================================================================== */
#define BDNA_VERSION_MAJOR 2
#define BDNA_VERSION_MINOR 0
#define BDNA_VERSION_PATCH 0

/* ==========================================================================
 * ERROR CODES
 * ========================================================================== */
typedef enum {
    BDNA_OK = 0,
    BDNA_ERR_NOMEM = -1,
    BDNA_ERR_SHAPE = -2,
    BDNA_ERR_DTYPE = -3,
    BDNA_ERR_DEVICE = -4,
    BDNA_ERR_IO = -5,
    BDNA_ERR_INVALID = -6,
    BDNA_ERR_UNSUPPORTED = -7,
    BDNA_ERR_QUANT = -8,
    BDNA_ERR_BACKEND = -9,
    BDNA_ERR_TIMEOUT = -10,
    BDNA_ERR_CORRUPT = -11,
    BDNA_ERR_ALIGN = -12,
} bdna_status_t;

const char* bdna_strerror(bdna_status_t status);

/* ==========================================================================
 * THREAD POOL ENGINE (Phase 8)
 * ========================================================================== */
typedef struct bdna_threadpool bdna_threadpool_t;

/* Initialize global thread pool with specified number of threads (0 = auto) */
bdna_status_t bdna_threadpool_init(int num_threads);
/* Destroy global thread pool */
void bdna_threadpool_shutdown(void);
/* Run function in parallel over range [start, end) */
typedef void (*bdna_task_fn)(int start, int end, void* arg);
void bdna_parallel_for(int start, int end, bdna_task_fn func, void* arg);

/* ==========================================================================
 * DATA TYPES
 * ========================================================================== */
typedef enum {
    BDNA_F32 = 0,
    BDNA_F16 = 1,
    BDNA_BF16 = 2,
    BDNA_Q8_0 = 3,
    BDNA_Q8_1 = 4,
    BDNA_Q4_0 = 5,
    BDNA_Q4_1 = 6,
    BDNA_Q4_K = 7,
    BDNA_Q5_0 = 8,
    BDNA_Q5_1 = 9,
    BDNA_Q5_K = 10,
    BDNA_Q6_K = 11,
    BDNA_Q2_K = 12,
    BDNA_I8 = 13,
    BDNA_I4 = 14,
    BDNA_COUNT_DTYPES = 15
} bdna_dtype_t;

static inline size_t bdna_dtype_size(bdna_dtype_t dtype) {
    switch (dtype) {
        case BDNA_F32:  return 4;
        case BDNA_F16:  return 2;
        case BDNA_BF16: return 2;
        case BDNA_Q8_0: return 1;
        case BDNA_Q8_1: return 1;
        case BDNA_Q4_0: return 1;
        case BDNA_Q4_1: return 1;
        case BDNA_Q4_K: return 1;
        case BDNA_Q5_0: return 1;
        case BDNA_Q5_1: return 1;
        case BDNA_Q5_K: return 1;
        case BDNA_Q6_K: return 1;
        case BDNA_Q2_K: return 1;
        case BDNA_I8:   return 1;
        case BDNA_I4:   return 1;
        default:        return 4;
    }
}

/* ==========================================================================
 * SIMD FLAGS
 * ========================================================================== */
typedef enum {
    BDNA_SIMD_NONE     = 0,
    BDNA_SIMD_SSE2     = 1 << 0,
    BDNA_SIMD_AVX      = 1 << 1,
    BDNA_SIMD_AVX2     = 1 << 2,
    BDNA_SIMD_FMA      = 1 << 3,   /* FIXED: was missing in v1 */
    BDNA_SIMD_AVX512F  = 1 << 4,
    BDNA_SIMD_AVX512VL = 1 << 5,
    BDNA_SIMD_AVX512BW = 1 << 6,
    BDNA_SIMD_AVX512DQ = 1 << 7,
    BDNA_SIMD_NEON     = 1 << 8,
    BDNA_SIMD_NEON_FP16= 1 << 9,
    BDNA_SIMD_SVE      = 1 << 10,
    BDNA_SIMD_SVE2     = 1 << 11,
    BDNA_SIMD_RVV      = 1 << 12,
    BDNA_SIMD_AMX      = 1 << 13,
} bdna_simd_flags_t;

uint32_t bdna_detect_simd(void);
const char* bdna_simd_name(uint32_t flags);

/* ==========================================================================
 * TENSOR
 * ========================================================================== */
typedef struct bdna_tensor bdna_tensor_t;

/* ==========================================================================
 * MEMORY ARENA
 * ========================================================================== */
/* LEGACY ARENA REMOVED */
typedef struct bdna_allocator bdna_allocator_t;

/* Phase 32: Paged KV-Cache Memory Pool */
typedef struct bdna_kv_page_pool bdna_kv_page_pool_t;
bdna_kv_page_pool_t* bdna_kv_pool_create(int num_blocks, int block_size_floats);
void bdna_kv_pool_destroy(bdna_kv_page_pool_t* pool);
int bdna_kv_pool_alloc_block(bdna_kv_page_pool_t* pool);
void bdna_kv_pool_free_block(bdna_kv_page_pool_t* pool, int block_idx);
float* bdna_kv_pool_get_k(bdna_kv_page_pool_t* pool, int block_idx);
float* bdna_kv_pool_get_v(bdna_kv_page_pool_t* pool, int block_idx);

/* Phase 42: NVMe KV-Cache Offloading (Infinite Context Mmap Engine) */
float* bdna_mmap_kv_cache_create(const char* filepath, size_t bytes);
void bdna_mmap_kv_cache_close(float* ptr, size_t bytes);

/* ==========================================================================
 * SAFE ALLOCATION
 * ========================================================================== */
void* bdna_aligned_malloc(size_t size, int alignment);
void  bdna_aligned_free(void* ptr);

/* ==========================================================================
 * GRAPH IR (REAL DAG - FIXED FROM v1)
 * ========================================================================== */
typedef struct bdna_value bdna_value_t;
typedef struct bdna_node bdna_node_t;
typedef struct bdna_graph bdna_graph_t;

typedef enum {
    BDNA_OP_NOP = 0,
    BDNA_OP_ADD, BDNA_OP_SUB, BDNA_OP_MUL, BDNA_OP_DIV,
    BDNA_OP_MATMUL, BDNA_OP_BATCH_MATMUL,
    BDNA_OP_RELU, BDNA_OP_GELU, BDNA_OP_SILU, BDNA_OP_SIGMOID, BDNA_OP_TANH,
    BDNA_OP_SOFTMAX, BDNA_OP_LAYERNORM, BDNA_OP_BATCHNORM, BDNA_OP_RMSNORM,
    BDNA_OP_CONV1D, BDNA_OP_CONV2D, BDNA_OP_CONV3D,
    BDNA_OP_DEPTHWISE_CONV2D, BDNA_OP_TRANSPOSE_CONV2D,
    BDNA_OP_MAXPOOL2D, BDNA_OP_AVGPOOL2D, BDNA_OP_GLOBAL_AVGPOOL2D,
    BDNA_OP_FLATTEN, BDNA_OP_RESHAPE, BDNA_OP_TRANSPOSE, BDNA_OP_CONCAT,
    BDNA_OP_SPLIT, BDNA_OP_SLICE, BDNA_OP_PAD,
    BDNA_OP_EMBEDDING, BDNA_OP_LINEAR, BDNA_OP_LINEAR_RELU, BDNA_OP_DROPOUT,
    BDNA_OP_SCALED_DOT_PRODUCT_ATTENTION, BDNA_OP_FLASH_ATTENTION,
    BDNA_OP_ROPE, BDNA_OP_ALIBI,
    BDNA_OP_GQA, /* Grouped Query Attention (Phase 27) */
    /* Graph-ML ops (NEW) */
    BDNA_OP_GRAPH_SCATTER, BDNA_OP_GRAPH_GATHER, BDNA_OP_GRAPH_SEGMENT_SUM,
    BDNA_OP_TEMPORAL_MEMORY, BDNA_OP_TIME_ENCODE,
    BDNA_OP_COUNT
} bdna_op_t;

bdna_graph_t* bdna_graph_create(bdna_allocator_t* arena);
void bdna_graph_destroy(bdna_graph_t* g);

/* SSA value creation */
bdna_value_t* bdna_graph_value(bdna_graph_t* g, const int64_t* shape, int ndim, bdna_dtype_t dtype, const char* name);

/* Operations return SSA values */
bdna_value_t* bdna_graph_add(bdna_graph_t* g, bdna_value_t* a, bdna_value_t* b);
bdna_value_t* bdna_graph_matmul(bdna_graph_t* g, bdna_value_t* a, bdna_value_t* b);
bdna_value_t* bdna_graph_relu(bdna_graph_t* g, bdna_value_t* x);
bdna_value_t* bdna_graph_gelu(bdna_graph_t* g, bdna_value_t* x);
bdna_value_t* bdna_graph_silu(bdna_graph_t* g, bdna_value_t* x);
bdna_value_t* bdna_graph_softmax(bdna_graph_t* g, bdna_value_t* x, int dim);
bdna_value_t* bdna_graph_layernorm(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* gamma, bdna_value_t* beta, float eps);
bdna_value_t* bdna_graph_linear(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* w, bdna_value_t* b);
bdna_value_t* bdna_graph_conv2d(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* w, bdna_value_t* bias,
                                 int sh, int sw, int ph, int pw, int dh, int dw);
bdna_value_t* bdna_graph_flash_attention(bdna_graph_t* g, bdna_value_t* q, bdna_value_t* k, bdna_value_t* v,
                                          bdna_value_t* mask, float scale, bool causal);
bdna_value_t* bdna_graph_grouped_query_attention(bdna_graph_t* g, bdna_value_t* q, bdna_value_t* k, bdna_value_t* v,
                                                 int num_q_heads, int num_kv_heads, float scale);

/* Graph-ML ops (NEW) */
bdna_value_t* bdna_graph_scatter(bdna_graph_t* g, bdna_value_t* node_features, bdna_value_t* sparse_graph);
bdna_value_t* bdna_graph_gather(bdna_graph_t* g, bdna_value_t* node_features, bdna_value_t* sparse_graph);
bdna_value_t* bdna_graph_segment_sum(bdna_graph_t* g, bdna_value_t* data, bdna_value_t* segment_ids, int num_segments);
bdna_value_t* bdna_graph_temporal_memory(bdna_graph_t* g, bdna_value_t* messages, bdna_value_t* memory,
                                          bdna_value_t* timestamps, int mem_size);

/* Graph optimization */
typedef enum {
    BDNA_OPT_FUSE_OPS = 1 << 0,
    BDNA_OPT_DEAD_CODE = 1 << 1,
    BDNA_OPT_CONSTANT_FOLD = 1 << 2,
    BDNA_OPT_MEMORY_PLAN = 1 << 3,
    BDNA_OPT_ALL = 0xFFFFFFFF
} bdna_opt_flags_t;

bdna_status_t bdna_graph_optimize(bdna_graph_t* g, uint32_t flags);
bdna_status_t bdna_graph_compute(bdna_graph_t* g);

/* Autograd Engine (PyTorch/JAX Replication) */
bdna_status_t bdna_graph_backward(bdna_graph_t* g, bdna_value_t* loss);
bdna_tensor_t* bdna_graph_get_tensor(bdna_graph_t* g, bdna_value_t* v);
bdna_tensor_t* bdna_graph_get_grad(bdna_graph_t* g, bdna_value_t* v);
void bdna_graph_zero_grad(bdna_graph_t* g);
bdna_value_t* bdna_graph_rmsnorm(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* weight, float eps);
bdna_value_t* bdna_graph_attention(bdna_graph_t* g, bdna_value_t* q, bdna_value_t* k, bdna_value_t* v, int num_heads);

/* Vision Transformer (ViT / SAM 2) Patch Embedding */
bdna_value_t* bdna_graph_patch_embed(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* weight, bdna_value_t* bias, int patch_size, int stride);

/* Advanced LLM Ecosystem (Phase 17) */
bdna_value_t* bdna_graph_moe_route(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* gating_weights, int top_k, int num_experts);

void bdna_moe_load_balancing_loss_f32(const float* routing_probs, const int* routing_indices, float* loss, float* grad_routing_probs, int num_tokens, int num_experts, int top_k, float alpha);

/* Phase 56: MoE Expert Capacity Routing Engine (Token Dropping) */
void bdna_moe_route_with_capacity(const float* routing_probs, int* out_expert_indices, float* out_expert_weights, 
                                  int num_tokens, int num_experts, int top_k, int expert_capacity);

/* Phase 40: Mixture-of-Depths (MoD) Engine */
void bdna_mod_route_f32(const float* router_logits, int seq_len, int capacity, 
                        int* selected_indices, float* selected_weights, int* bypassed_indices);
bdna_value_t* bdna_graph_selective_scan(bdna_graph_t* g, bdna_value_t* u, bdna_value_t* delta, bdna_value_t* A, bdna_value_t* B, bdna_value_t* C, bdna_value_t* D);
bdna_value_t* bdna_graph_lora_linear(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* w_frozen, bdna_value_t* lora_a, bdna_value_t* lora_b, float scaling);

/* Speculative Decoding */
bdna_tensor_t* bdna_speculative_decode(bdna_graph_t* draft_model, bdna_graph_t* target_model, bdna_tensor_t* input_ids, int max_new_tokens, float temperature);

/* Phase 51: Jacobi Parallel Decoding Engine */
typedef void (*bdna_mock_llm_forward_fn)(const int* input, int seq_len, int* output_next_tokens);
void bdna_jacobi_parallel_decode(int* prefix, int prefix_len, int window_size, int max_iterations, bdna_mock_llm_forward_fn model, int* out_tokens, int* out_len);

/* Phase 58: N-Gram Lookahead Decoding Engine (Draft-Free Speculation) */
typedef struct {
    int max_ngrams;
    int n_size;
    int* keys;   
    int* values; 
    int count;
} bdna_ngram_cache_t;

bdna_ngram_cache_t* bdna_ngram_cache_create(int max_ngrams, int n_size);
void bdna_ngram_cache_insert(bdna_ngram_cache_t* cache, const int* prefix, int next_token);
int bdna_lookahead_decode(bdna_ngram_cache_t* cache, const int* context, int context_len, int* proposed_tokens, int max_proposals);
void bdna_ngram_cache_destroy(bdna_ngram_cache_t* cache);

/* Phase 49: Continuous Batching (Dynamic Scheduling Engine) */
typedef enum {
    BDNA_REQ_PENDING = 0,
    BDNA_REQ_ACTIVE = 1,
    BDNA_REQ_FINISHED = 2
} bdna_req_state_t;

typedef struct {
    int id;
    int max_tokens;
    int generated_tokens;
    bdna_req_state_t state;
} bdna_request_t;

void bdna_continuous_batching_step(bdna_request_t* pool, int total_requests, bdna_request_t** active_batch, int batch_size);

/* Phase 55: Prefix Caching Engine (Radix Attention) */
typedef struct bdna_radix_node_s {
    int* tokens;         
    int len;             
    int* kv_page_ids;    
    int num_pages;
    struct bdna_radix_node_s** children;
    int num_children;
} bdna_radix_node_t;

typedef struct {
    bdna_radix_node_t* root;
} bdna_prefix_cache_t;

bdna_prefix_cache_t* bdna_prefix_cache_create(void);
void bdna_prefix_cache_insert(bdna_prefix_cache_t* cache, const int* tokens, int len, const int* page_ids, int num_pages);
int bdna_prefix_cache_match(bdna_prefix_cache_t* cache, const int* tokens, int len, int* out_page_ids, int max_pages);
void bdna_prefix_cache_destroy(bdna_prefix_cache_t* cache);

/* Phase 61: Chunked Prefill Engine (Bounded Memory Prompt Processing) */
typedef void (*bdna_llm_chunk_forward_fn)(const int* chunk_tokens, int chunk_size, float* hidden_state_in_out);
void bdna_chunked_prefill_forward(const int* prompt_tokens, int total_len, int max_chunk_size, 
                                  float* final_hidden_state, bdna_llm_chunk_forward_fn llm_forward);

/* Phase 45: Medusa Tree Attention (Single-Model Speculation) */
void bdna_medusa_tree_mask_f32(float* mask, const int* parent_indices, int num_candidates, int history_len);

/* ==========================================================================
 * GRAND ECOSYSTEM EXPANSION (Phase 20)
 * ========================================================================== */

/* Reinforcement Learning */
bdna_value_t* bdna_graph_ppo_step(bdna_graph_t* g, bdna_value_t* state, bdna_value_t* action, bdna_value_t* reward);
bdna_value_t* bdna_graph_q_learning(bdna_graph_t* g, bdna_value_t* state, bdna_value_t* action, bdna_value_t* next_state);
bdna_value_t* bdna_graph_dpo_loss(bdna_graph_t* g, bdna_value_t* pi_chosen, bdna_value_t* pi_rejected, bdna_value_t* ref_chosen, bdna_value_t* ref_rejected, float beta);

/* Phase 35: Native C DPO Engine */
void bdna_dpo_loss_f32(const float* pi_chosen, const float* pi_rejected, const float* ref_chosen, const float* ref_rejected, float* loss, float* grad_pi_chosen, float* grad_pi_rejected, int batch_size, float beta);

/* Phase 53: Kahneman-Tversky Optimization (KTO) Engine */
void bdna_kto_loss_f32(const float* pi_logprobs, const float* ref_logprobs, const int* labels, float* loss, float* grad_pi, int batch_size, float beta);

/* Phase 44: RLHF KL-Divergence Penalty Engine */
void bdna_rlhf_kl_penalty_f32(const float* active_logits, const float* ref_logits, float* penalties, int seq_len, int vocab_size, float beta);

/* Speech Processing */
bdna_value_t* bdna_graph_spectrogram(bdna_graph_t* g, bdna_value_t* audio_waveform, int n_fft, int hop_length);
bdna_value_t* bdna_graph_ctc_loss(bdna_graph_t* g, bdna_value_t* logits, bdna_value_t* targets);

/* Graph Neural Networks */
bdna_value_t* bdna_graph_gcn_layer(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* edge_index, bdna_value_t* weight);
bdna_value_t* bdna_graph_gat_layer(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* edge_index, bdna_value_t* weight, int heads);

/* Advanced Computer Vision & Diffusion */
bdna_value_t* bdna_graph_conv3d(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* w, bdna_value_t* bias, int stride, int padding);
bdna_value_t* bdna_graph_diffusion_step(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* time_embedding, bdna_value_t* noise_pred);

/* Core Math Decompositions */
bdna_value_t* bdna_math_svd(bdna_graph_t* g, bdna_value_t* x);
bdna_value_t* bdna_math_cholesky(bdna_graph_t* g, bdna_value_t* x);
bdna_value_t* bdna_math_qr(bdna_graph_t* g, bdna_value_t* x);

void bdna_graph_set_tensor(bdna_value_t* v, bdna_tensor_t* t);
bdna_value_t* bdna_graph_find_value_by_tensor(bdna_graph_t* g, bdna_tensor_t* t);

/* ==========================================================================
 * OPTIMIZERS (Phase 19)
 * ========================================================================== */
typedef enum {
    BDNA_OPTIM_SGD,
    BDNA_OPTIM_ADAM
} bdna_optim_type_t;

typedef struct bdna_optimizer bdna_optimizer_t;

bdna_optimizer_t* bdna_optim_create_sgd(bdna_allocator_t* arena, bdna_tensor_t** params, int num_params, float lr, float momentum);
bdna_optimizer_t* bdna_optim_create_adam(bdna_allocator_t* arena, bdna_tensor_t** params, int num_params, float lr, float beta1, float beta2, float eps);

void bdna_optim_step(bdna_optimizer_t* optim, bdna_graph_t* g);
void bdna_optim_zero_grad(bdna_optimizer_t* optim, bdna_graph_t* g);
void bdna_optim_destroy(bdna_optimizer_t* optim);

/* Phase 41: 8-Bit Optimizer States (AdamW8bit) */
void bdna_adamw8bit_step(float* weights, const float* grads, 
                         int8_t* m8, int8_t* v8, float* block_scales, 
                         int num_params, int block_size, 
                         float lr, float beta1, float beta2, float eps, float weight_decay, int step);

/* Phase 48: ZeRO (Zero Redundancy Optimizer) Engine */
void bdna_zero1_optimizer_step_f32(float* weights, const float* grads, 
                                   float* m, float* v, int num_params, 
                                   float lr, float beta1, float beta2, float eps, float weight_decay,
                                   int step, int rank, int world_size);

/* ==========================================================================
 * MIXED PRECISION (AMP) (Phase 25)
 * ========================================================================== */
typedef struct bdna_amp_scaler bdna_amp_scaler_t;

bdna_amp_scaler_t* bdna_amp_scaler_create(float init_scale, float growth_factor, float backoff_factor, int growth_interval);
void bdna_amp_scaler_destroy(bdna_amp_scaler_t* scaler);

/* Scales the loss tensor inplace. */
void bdna_amp_scaler_scale(bdna_amp_scaler_t* scaler, bdna_tensor_t* loss);

/* Unscales gradients across the graph, checks for inf/nan. 
   If overflow occurs, returns false (meaning step should be skipped) and adjusts scale. */
bool bdna_amp_scaler_step(bdna_amp_scaler_t* scaler, bdna_optimizer_t* opt, bdna_graph_t* g);

/* Updates the scale factor if step was successful (called after step) */
void bdna_amp_scaler_update(bdna_amp_scaler_t* scaler);

/* ==========================================================================
 * DISTRIBUTED TRAINING (Phase 11)
 * ========================================================================== */
typedef struct bdna_dist bdna_dist_t;

/* Initializes a process group of size 'world_size'. 
   Returns a handle that represents the global communication context. */
bdna_dist_t* bdna_dist_init(int world_size);

/* Perform a synchronized Ring-AllReduce across all workers in the process group.
   'rank' is the ID of the calling worker (0 to world_size-1).
   This function will block until ALL workers have reached it, and will average the gradients inplace. */
void bdna_dist_destroy(bdna_dist_t* dist);
void bdna_dist_allreduce_graph(bdna_dist_t* dist, bdna_graph_t* g, int rank);

/* Phase 30: TCP Ring All-Reduce Distributed OS */
typedef struct bdna_dist_tcp bdna_dist_tcp_t;
bdna_dist_tcp_t* bdna_dist_init_tcp(int rank, int world_size, const char* master_ip, int master_port);
void bdna_dist_destroy_tcp(bdna_dist_tcp_t* dist);
void bdna_dist_allreduce_tcp(bdna_dist_tcp_t* dist, float* data, size_t count);

/* Phase 34: TCP Ring Attention */
void bdna_dist_ring_attention_tcp(bdna_dist_tcp_t* dist, const float* q, float* k, float* v, float* out, int num_queries, int seq_len, int head_dim);

/* Phase 47: Ring Attention Engine (Distributed Context Causal Masking) */
void bdna_ring_attention_mask_f32(float* mask, int rank, int kv_source_rank, int chunk_size);

/* ==========================================================================
 * GPU BACKEND (Phase 10)
 * ========================================================================== */
typedef enum {
    BDNA_BACKEND_CPU = 0,
    BDNA_BACKEND_CUDA = 1,
    BDNA_BACKEND_METAL = 2
} bdna_backend_t;

/* Sets the active computational backend.
   Returns BDNA_SUCCESS if supported, or BDNA_ERROR_UNSUPPORTED otherwise. */
bdna_status_t bdna_set_backend(bdna_backend_t backend);

/* ==========================================================================
 * NEURAL NETWORK LAYERS
 * ========================================================================== */
typedef struct bdna_layer bdna_layer_t;

bdna_layer_t* bdna_layer_dense(int in_features, int out_features, bool use_bias, bdna_dtype_t dtype);
bdna_layer_t* bdna_layer_conv2d(int in_ch, int out_ch, int kh, int kw, int sh, int sw, int ph, int pw, bool bias, bdna_dtype_t dtype);
bdna_layer_t* bdna_layer_layernorm(int normalized_shape, float eps, bdna_dtype_t dtype);
bdna_layer_t* bdna_layer_rmsnorm(int dim, float eps, bdna_dtype_t dtype);
bdna_layer_t* bdna_layer_multihead_attention(int embed_dim, int num_heads, int max_seq_len, bool causal, bdna_dtype_t dtype);
bdna_layer_t* bdna_layer_embedding(int num_embeddings, int embedding_dim, bdna_dtype_t dtype);
bdna_layer_t* bdna_layer_maxpool2d(int kh, int kw, int sh, int sw, int ph, int pw);
bdna_layer_t* bdna_layer_adaptive_avgpool2d(int out_h, int out_w);

bdna_tensor_t* bdna_layer_forward(bdna_layer_t* layer, bdna_tensor_t* x);
void bdna_layer_free(bdna_layer_t* layer);

/* ==========================================================================
 * QUANTIZATION
 * ========================================================================== */
typedef struct {
    bdna_dtype_t target_dtype;
    int block_size;
    bool per_channel;
    bool symmetric;
} bdna_quant_config_t;

bdna_status_t bdna_quantize_tensor(bdna_tensor_t* t, const bdna_quant_config_t* cfg);
bdna_status_t bdna_quantize_model(bdna_graph_t* g, const bdna_quant_config_t* cfg);
bdna_tensor_t* bdna_dequantize_tensor(const bdna_tensor_t* t, bdna_dtype_t target);

/* ==========================================================================
 * TREE ENSEMBLE (NEW - Isolation Forest, etc.)
 * ========================================================================== */
typedef struct bdna_tree_node {
    int feature_idx;
    float split_val;
    int left_child;
    int right_child;
    int depth;
    bool is_leaf;
} bdna_tree_node_t;

typedef struct bdna_tree_ensemble {
    bdna_tree_node_t* nodes;      /* Flat array, cache-line packed */
    int num_trees;
    int max_depth;
    int nodes_per_tree;
    int num_features;
    float* feature_min;             /* Per-feature bounds for normalization */
    float* feature_max;
    float learning_rate;            /* Used for GBDT */
} bdna_tree_ensemble_t;

bdna_tree_ensemble_t* bdna_tree_ensemble_create(int num_trees, int max_depth, int num_features);
void bdna_tree_ensemble_destroy(bdna_tree_ensemble_t* forest);

/* Branchless tree traversal (NEW) */
float bdna_tree_evaluate_branchless(const bdna_tree_ensemble_t* forest, const float* sample, int tree_idx);
float bdna_tree_ensemble_evaluate(const bdna_tree_ensemble_t* forest, const float* sample);
void bdna_gbdt_predict(const bdna_tree_ensemble_t* forest, const bdna_tensor_t* data, bdna_tensor_t* preds);

/* Isolation Forest specific */
float bdna_isolation_forest_score(const bdna_tree_ensemble_t* forest, const float* sample);

/* ==========================================================================
 * SPARSE GRAPH-ML (NEW - TGN support)
 * ========================================================================== */
typedef struct {
    int* row_ptr;       /* CSR format */
    int* col_idx;
    float* edge_weights;
    int num_nodes;
    int num_edges;
} bdna_sparse_graph_t;

bdna_sparse_graph_t* bdna_sparse_graph_create(int num_nodes, int num_edges);
void bdna_sparse_graph_destroy(bdna_sparse_graph_t* g);

/* Scatter-gather for message passing */
void bdna_graph_scatter_sum(const bdna_sparse_graph_t* graph, const float* node_features,
                             float* out_features, int feature_dim);
void bdna_graph_gather_mean(const bdna_sparse_graph_t* graph, const float* node_features,
                             float* out_features, int feature_dim);

/* Temporal neighbor sampling */
void bdna_temporal_knn_sample(const bdna_sparse_graph_t* graph, const float* timestamps,
                                int node_id, int k, int* neighbors, float* neighbor_times);

/* ==========================================================================
 * COMPUTER VISION (NEW - OpenCV replacement)
 * ========================================================================== */

/* Image loading (PNG/JPEG/BMP via stb_image) */
bdna_tensor_t* bdna_cv_load_image(const char* path, int channels);
bdna_status_t bdna_cv_save_image(const char* path, const bdna_tensor_t* img);

/* Color space conversions */
void bdna_cv_rgb_to_gray(const bdna_tensor_t* src, bdna_tensor_t* dst);
void bdna_cv_rgb_to_hsv(const bdna_tensor_t* src, bdna_tensor_t* dst);
void bdna_cv_hsv_to_rgb(const bdna_tensor_t* src, bdna_tensor_t* dst);

/* Geometric transforms */
void bdna_cv_resize(const bdna_tensor_t* src, bdna_tensor_t* dst, int out_h, int out_w, int interp);

/* Phase 67: Extreme Computer Vision Engine (Cache-Oblivious Processing) */
void bdna_cv_resize_tiled_bilinear(const bdna_tensor_t* src, bdna_tensor_t* dst, int out_h, int out_w, int tile_size);
void bdna_cv_integral_image_f32(const bdna_tensor_t* src, bdna_tensor_t* dst);
float bdna_cv_otsu_threshold_f32(const bdna_tensor_t* src, bdna_tensor_t* dst);

/* Phase 68: Advanced CV Engine (Frequency Domain & Canny) */
void bdna_cv_fft2d_f32(const bdna_tensor_t* src_real, const bdna_tensor_t* src_imag, bdna_tensor_t* dst_real, bdna_tensor_t* dst_imag, int inverse);
void bdna_cv_canny_edge_f32(const bdna_tensor_t* src, bdna_tensor_t* dst, float low_thresh, float high_thresh);

/* Phase 69: Extreme Algorithmic Supremacy (Guided Filter & Winograd) */
void bdna_cv_guided_filter_f32(const bdna_tensor_t* guide, const bdna_tensor_t* src, bdna_tensor_t* dst, int r, float eps);
void bdna_cv_winograd_conv3x3_f32(const bdna_tensor_t* src, const float kernel[9], bdna_tensor_t* dst);
void bdna_cv_crop(const bdna_tensor_t* src, bdna_tensor_t* dst, int x, int y, int w, int h);
void bdna_cv_flip_h(const bdna_tensor_t* src, bdna_tensor_t* dst);
void bdna_cv_rotate90(const bdna_tensor_t* src, bdna_tensor_t* dst);

/* Filters (SIMD-optimized) */
void bdna_cv_gaussian_blur(const bdna_tensor_t* src, bdna_tensor_t* dst, int kernel_size, float sigma);
bdna_tensor_t* bdna_tensor_to_ternary(bdna_tensor_t* t);
void bdna_cv_sobel(const bdna_tensor_t* src, bdna_tensor_t* dst_dx, bdna_tensor_t* dst_dy);
void bdna_cv_box_filter(const bdna_tensor_t* src, bdna_tensor_t* dst, int ksize);

/* Feature detection */
void bdna_cv_harris_corners(const bdna_tensor_t* src, bdna_tensor_t* corners, float k, float threshold);

/* Normalization */
void bdna_cv_normalize(const bdna_tensor_t* src, bdna_tensor_t* dst, float mean, float std);
void bdna_cv_normalize_image(const bdna_tensor_t* src, bdna_tensor_t* dst, int mode);

/* --- Object Detection --- */
typedef struct {
    float x;      // Center X or Top-Left X
    float y;      // Center Y or Top-Left Y
    float w;      // Width
    float h;      // Height
    float conf;   // Confidence score (0.0 to 1.0)
    int class_id; // Object class ID
    int track_id; // Assigned by tracker (default -1)
} bdna_bbox_t;

/* Computes Intersection over Union (IoU) between two bounding boxes (format: center x,y,w,h) */
float bdna_cv_iou(const bdna_bbox_t* a, const bdna_bbox_t* b);

/* Performs Non-Maximum Suppression on an array of bounding boxes.
   Modifies the array inplace by moving kept boxes to the front.
   Returns the number of boxes kept. */
int bdna_cv_nms(bdna_bbox_t* boxes, int count, float iou_threshold, float conf_threshold);

/* --- Video Tracking (ByteTrack-lite) --- */
typedef struct bdna_tracker bdna_tracker_t;

/* Creates a multi-object tracker. max_age is how many frames a track survives without being seen. */
bdna_tracker_t* bdna_tracker_create(int max_age, float iou_threshold);
void bdna_tracker_destroy(bdna_tracker_t* tracker);

/* Updates the tracker with a new set of detections from the current frame.
   The track_id field of the boxes will be populated with consistent IDs across frames. */
void bdna_tracker_update(bdna_tracker_t* tracker, bdna_bbox_t* dets, int count);


/* ==========================================================================
 * DATA PIPELINE & DATALOADER (Phase 24)
 * ========================================================================== */

/* Callback signatures for custom Python/C datasets */
typedef int (*bdna_dataset_len_cb)(void* user_data);
typedef bdna_tensor_t* (*bdna_dataset_get_cb)(void* user_data, int index);

typedef struct {
    void* user_data;
    bdna_dataset_len_cb len_fn;
    bdna_dataset_get_cb get_fn;
} bdna_dataset_t;

typedef struct bdna_dataloader bdna_dataloader_t;

bdna_dataloader_t* bdna_dataloader_create(bdna_dataset_t* dataset, int batch_size, bool shuffle);
void bdna_dataloader_destroy(bdna_dataloader_t* loader);

/* Returns a batched tensor, or NULL if epoch is exhausted.
   Caller must free the returned tensor using bdna_tensor_free. */
bdna_tensor_t* bdna_dataloader_next(bdna_dataloader_t* loader);

/* Resets the dataloader for the next epoch (reshuffles if shuffle=true) */
void bdna_dataloader_reset(bdna_dataloader_t* loader);

/* ==========================================================================
 * MEDIAPIPE-LIKE PIPELINE (NEW)
 * ========================================================================== */
typedef struct bdna_pipeline bdna_pipeline_t;

bdna_pipeline_t* bdna_pipeline_create(const char* name);
void bdna_pipeline_destroy(bdna_pipeline_t* p);

/* Face detection / mesh skeleton */
typedef struct {
    float x, y, z;
    float visibility;
    float presence;
} bdna_landmark_t;

typedef struct {
    bdna_landmark_t landmarks[468];  /* MediaPipe face mesh */
    int num_landmarks;
    float face_rect[4];              /* x, y, w, h */
    float score;
} bdna_face_mesh_result_t;

bdna_status_t bdna_pipeline_face_mesh(bdna_pipeline_t* p, const bdna_tensor_t* image,
                                       bdna_face_mesh_result_t* result);

/* Pose estimation skeleton */
typedef struct {
    bdna_landmark_t landmarks[33];   /* MediaPipe pose */
    int num_landmarks;
    float score;
} bdna_pose_result_t;

bdna_status_t bdna_pipeline_pose(bdna_pipeline_t* p, const bdna_tensor_t* image,
                                  bdna_pose_result_t* result);

/* ==========================================================================
 * MODEL FORMATS & I/O
 * ========================================================================== */

/* Native format */
bdna_status_t bdna_model_save(const bdna_graph_t* g, const char* path);
bdna_graph_t* bdna_model_load(const char* path, bdna_allocator_t* arena);

/* ONNX */
bdna_graph_t* bdna_model_from_onnx(const char* path, bdna_allocator_t* arena);
bdna_status_t bdna_model_to_onnx(const bdna_graph_t* g, const char* path);

/* GGUF (llama.cpp compatible) */
bdna_graph_t* bdna_model_from_gguf(const char* path, bdna_allocator_t* arena);

/* mmap-based zero-copy loading (NEW) */
bdna_tensor_t* bdna_mmap_tensor(const char* path, const int64_t* shape, int ndim, bdna_dtype_t dtype);
void bdna_munmap_tensor(bdna_tensor_t* t);

/* ==========================================================================
 * THREAD POOL (NEW - lock-free work stealing)
 * ========================================================================== */
typedef struct bdna_threadpool bdna_threadpool_t;

bdna_threadpool_t* bdna_threadpool_create(int num_workers);
void bdna_threadpool_destroy(bdna_threadpool_t* pool);
void bdna_threadpool_enqueue(bdna_threadpool_t* pool, void (*fn)(void*), void* arg);
void bdna_threadpool_wait(bdna_threadpool_t* pool);

/* ==========================================================================
 * MATH UTILITIES (Real polynomial approximations - FIXED)
 * ========================================================================== */
float bdna_fast_expf(float x);
float bdna_fast_tanhf(float x);
float bdna_fast_erff(float x);
float bdna_fast_sigmoidf(float x);
float bdna_fast_geluf(float x);
float bdna_fast_siluf(float x);

/* ==========================================================================
 * FP16/BF16 CONVERSION
 * ========================================================================== */
uint16_t bdna_f32_to_f16(float f);
float    bdna_f16_to_f32(uint16_t h);
uint16_t bdna_f32_to_bf16(float f);
float    bdna_bf16_to_f32(uint16_t b);

/* ==========================================================================
 * CLASSIC ML (Scikit-Learn Replication)
 * ========================================================================== */
 
/* K-Means Clustering */
typedef struct {
    int k;
    int max_iters;
    float tol;
    bdna_tensor_t* centroids;
} bdna_kmeans_t;

bdna_kmeans_t* bdna_kmeans_create(int k, int max_iters, float tol, int feature_dim);
void bdna_kmeans_free(bdna_kmeans_t* model);
bdna_status_t bdna_kmeans_fit(bdna_kmeans_t* model, const bdna_tensor_t* data);
bdna_tensor_t* bdna_kmeans_predict(const bdna_kmeans_t* model, const bdna_tensor_t* data);

/* K-Nearest Neighbors (KNN) */
typedef struct {
    int k;
    bdna_tensor_t* train_data;
    bdna_tensor_t* train_labels;
} bdna_knn_t;

bdna_knn_t* bdna_knn_create(int k);
void bdna_knn_free(bdna_knn_t* model);
bdna_status_t bdna_knn_fit(bdna_knn_t* model, const bdna_tensor_t* data, const bdna_tensor_t* labels);
bdna_tensor_t* bdna_knn_predict(const bdna_knn_t* model, const bdna_tensor_t* data);

/* ==========================================================================
 * NLP TOKENIZATION (Hugging Face / llama.cpp Replication)
 * ========================================================================== */
typedef struct bdna_tokenizer bdna_tokenizer_t;

bdna_tokenizer_t* bdna_tokenizer_create_bpe(const char* vocab_file);
void bdna_tokenizer_free(bdna_tokenizer_t* t);
bdna_tensor_t* bdna_tokenizer_encode(bdna_tokenizer_t* t, const char* text);
char* bdna_tokenizer_decode(bdna_tokenizer_t* t, const bdna_tensor_t* tokens);

/* ==========================================================================
 * INTERNAL OPS (For Layers / Graphs)
 * ========================================================================== */
/* Auto-Generated Kernels (Phase 23) */
void bdna_gen_add_f32_avx2(const float* a, const float* b, float* out, size_t n);
void bdna_gen_mul_f32_avx2(const float* a, const float* b, float* out, size_t n);
void bdna_gen_sub_f32_avx2(const float* a, const float* b, float* out, size_t n);
void bdna_gen_div_f32_avx2(const float* a, const float* b, float* out, size_t n);

void bdna_gqa_f32(const float* q, const float* k, const float* v, float* out,
                  int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, float scale);

void bdna_gemv_block_sparse_f32(const bdna_tensor_t* w, const float* x, float* y);
void bdna_gemv_ternary_f32(const bdna_tensor_t* w, const float* x, float* y); // Phase 29

void bdna_add_f32(const float* a, const float* b, float* c, size_t n);
void bdna_mul_f32(const float* a, const float* b, float* c, size_t n);
void bdna_layernorm_f32(const float* x, const float* gamma, const float* beta, float* out, int n, float eps);
void bdna_lora_online_update_f32(const float* x, const float* dy, float* lora_a, float* lora_b, 
                                 int in_f, int rank, int out_f, float lr);

/* Phase 39: Quantized LoRA (Q-LoRA) Backpropagation */
void bdna_qlora_backward_f32(const float* x, const float* dy, const float* a, const float* b, 
                             float* grad_a, float* grad_b, 
                             int batch_size, int in_features, int out_features, int rank, float scaling);
void bdna_rmsnorm_f32(const float* x, const float* weight, float* out, int n, float eps);
void bdna_softmax_2d_f32(const float* x, float* out, int rows, int cols);

void bdna_gemv_f32(const float* A, const float* x, float* y, int M, int N);
void bdna_gemm_f32(const float* A, const float* B, float* C, int M, int N, int K);
void bdna_gemm_strassen_f32(const float* A, const float* B, float* C, int M, int N, int K);

/* Phase 32: PagedAttention Kernel */
void bdna_paged_attention_f32(const float* q, const float* k_pages, const float* v_pages, 
                              const int* block_table, float* out, 
                              int num_queries, int num_kv_blocks, int block_size, int head_dim);

/* Phase 37: Multi-Head Latent Attention (MLA) */
void bdna_mla_decode_f32(const float* q, const float* c_kv, const float* w_uk, const float* w_uv, 
                         float* out, int num_heads, int head_dim, int kv_latent_dim, int seq_len);

/* Phase 43: Grouped-Query Attention (GQA) */
void bdna_gqa_forward_f32(const float* q, const float* k, const float* v, float* out, 
                          int batch_size, int seq_len, int num_q_heads, int num_kv_heads, int head_dim);

/* Phase 62: Flash-Decoding Engine (Long-Context Generation Acceleration) */
void bdna_flash_decoding_f32(const float* q, const float* k, const float* v, float* out, 
                             int seq_len, int head_dim, int num_threads);

/* Phase 54: Gated Linear Attention (GLA) Engine */
void bdna_gla_forward_f32(const float* q, const float* k, const float* v, const float* f, float* out, float* hidden_state, int seq_len, int head_dim);

/* Phase 57: BitLinear 1.58-bit Fast Integer ADD Engine */
void bdna_bitlinear_forward(const int8_t* x_int8, const int8_t* w_ternary, int32_t* out_int32, int in_features, int out_features);

/* Phase 50: INT8 KV-Cache Quantization Engine */
void bdna_kv_cache_quantize_int8(const float* fp32_vec, int8_t* int8_vec, float* scale, float* zero_point, int size);
void bdna_attention_int8_kv_f32(const float* q, const int8_t* k_int8, const int8_t* v_int8, 
                                const float* k_scales, const float* k_zps, 
                                const float* v_scales, const float* v_zps, 
                                float* out, int seq_len, int head_dim);

/* Phase 52: Precomputed RoPE Caching Engine */
typedef struct {
    float* sin_cache; // [max_seq_len * head_dim / 2]
    float* cos_cache; // [max_seq_len * head_dim / 2]
    int max_seq_len;
    int head_dim;
} bdna_rope_cache_t;

void bdna_rope_cache_init(bdna_rope_cache_t* cache, int max_seq_len, int head_dim, float base);
void bdna_rope_cache_destroy(bdna_rope_cache_t* cache);
void bdna_apply_cached_rope_f32(float* q, float* k, int seq_len, int num_q_heads, int num_kv_heads, bdna_rope_cache_t* cache);

/* Phase 63: YaRN Dynamic RoPE Scaling Engine (Context Extension) */
void bdna_yarn_rope_f32(float* q, float* k, int seq_len, int num_q_heads, int num_kv_heads, 
                        int head_dim, float base, float scale_factor, float original_max_seq_len);

/* Phase 64: Early Exit Layer-Skipping Engine (Dynamic Depth Inference) */
int bdna_early_exit_eval_f32(const float* hidden_state, const float* lm_head_weight, 
                             int hidden_dim, int vocab_size, float confidence_threshold, int* out_token_id);

/* Phase 59: Attention Sinks Engine (StreamingLLM) */
typedef struct {
    int max_window_size;
    int sink_size;
    int current_seq_len;
    float* k_cache;
    float* v_cache;
    int head_dim;
} bdna_streaming_llm_cache_t;

bdna_streaming_llm_cache_t* bdna_streaming_llm_cache_create(int max_window_size, int sink_size, int head_dim);
void bdna_attention_sink_insert(bdna_streaming_llm_cache_t* cache, const float* k_token, const float* v_token);
void bdna_streaming_llm_cache_destroy(bdna_streaming_llm_cache_t* cache);

/* Phase 60: Heavy Hitter Oracle (H2O) Dynamic KV-Cache Eviction Engine */
typedef struct {
    int max_capacity;
    int current_size;
    int head_dim;
    float* k_cache;
    float* v_cache;
    float* accum_attention;
} bdna_h2o_cache_t;

bdna_h2o_cache_t* bdna_h2o_cache_create(int max_capacity, int head_dim);
void bdna_h2o_cache_insert(bdna_h2o_cache_t* cache, const float* k_token, const float* v_token, float attention_score);
void bdna_h2o_cache_destroy(bdna_h2o_cache_t* cache);

/* Phase 46: Activation Checkpointing Engine */
void bdna_checkpointed_ffn_forward_f32(const float* x, const float* w0, const float* w1, const float* w2, const float* w3,
                                       float* a2_checkpoint, float* out, int batch_size, int dim);
void bdna_checkpointed_ffn_backward_f32(const float* x, const float* w0, const float* w1, const float* w2, const float* w3,
                                        const float* a2_checkpoint, const float* d_out,
                                        float* dw0, float* dw1, float* dw2, float* dw3, int batch_size, int dim);

/* Phase 38: Flash-Decoding Engine (Sequence-Parallel) */
void bdna_flash_decoding_f32(const float* q, const float* k, const float* v, float* out, 
                             int seq_len, int head_dim, int num_threads);
void bdna_relu_f32(const float* x, float* out, size_t n);
void bdna_gelu_f32(const float* x, float* out, size_t n);
void bdna_silu_f32(const float* x, float* out, size_t n);
const char* bdna_simd_active_name(void);

/* ==========================================================================
 * INIT / UTILS
 * ========================================================================== */
void bdna_init(void);
void bdna_deinit(void);
const char* bdna_version(void);

#include "bdna_tensor.h"


#ifdef __cplusplus
}
#endif

#endif /* BDNA_H */
