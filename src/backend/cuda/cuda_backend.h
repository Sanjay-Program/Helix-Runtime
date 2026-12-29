#ifndef HELIX_CUDA_BACKEND_H
#define HELIX_CUDA_BACKEND_H

#include "../backend.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HELIX_CUDA_MAX_DEVICES 16
#define HELIX_CUDA_MAX_GRAPHS  32

typedef enum {
    HELIX_CUDA_ARCH_UNKNOWN   = 0,
    HELIX_CUDA_ARCH_AMPERE    = 1, /* SM 8.0 / 8.6 */
    HELIX_CUDA_ARCH_ADA       = 2, /* SM 8.9 */
    HELIX_CUDA_ARCH_HOPPER    = 3, /* SM 9.0 */
    HELIX_CUDA_ARCH_BLACKWELL = 4  /* SM 10.0 / 12.0 */
} helix_cuda_arch_t;

typedef enum {
    HELIX_CUDA_GEMM_UNSUPPORTED  = 0,
    HELIX_CUDA_GEMM_CUBLAS_F32   = 1,
    HELIX_CUDA_GEMM_CUBLAS_TF32  = 2,
    HELIX_CUDA_GEMM_CUBLAS_FP16  = 3,
    HELIX_CUDA_GEMM_CUBLAS_BF16  = 4,
    HELIX_CUDA_GEMM_CUBLASLT_FP8 = 5,
    HELIX_CUDA_GEMM_NVFP4_TC     = 6,
    HELIX_CUDA_GEMM_WARP_Q4K     = 7,
    HELIX_CUDA_GEMM_WARP_Q6K     = 8,
    HELIX_CUDA_GEMM_WARP_Q8_0    = 9
} helix_cuda_gemm_path_t;

typedef enum {
    HELIX_CUDA_DTYPE_F32  = 0,
    HELIX_CUDA_DTYPE_F16  = 1,
    HELIX_CUDA_DTYPE_BF16 = 2,
    HELIX_CUDA_DTYPE_FP8  = 3,
    HELIX_CUDA_DTYPE_Q4K  = 12,
    HELIX_CUDA_DTYPE_Q6K  = 14,
    HELIX_CUDA_DTYPE_Q8_0 = 8,
    HELIX_CUDA_DTYPE_NVFP4 = 100
} helix_cuda_dtype_t;

typedef struct {
    int device_index;
    int major;
    int minor;
    helix_cuda_arch_t arch;
    int sm_count;
    int warp_size;
    size_t shared_mem_per_block;
    size_t shared_mem_per_sm;
    size_t l2_cache_bytes;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    double peak_bw_gbps;
    int has_tf32;
    int has_bf16;
    int has_fp8;       /* SM 8.9+ */
    int has_tma;       /* SM 9.0+ */
    int has_nvfp4;     /* SM 10.0+ */
    int has_graphs;    /* SM 7.0+ */
    char pci_bus_id[32];
    char name[128];
} helix_cuda_caps_t;

typedef struct {
    int device_count;
    uint8_t p2p_matrix[HELIX_CUDA_MAX_DEVICES][HELIX_CUDA_MAX_DEVICES];
    uint64_t total_vram_bytes[HELIX_CUDA_MAX_DEVICES];
    int all_same_arch;
} helix_cuda_topology_t;

typedef struct {
    uint64_t pool_alloc_hits;
    uint64_t pool_alloc_misses;
    uint64_t pool_bytes_reserved;
    uint64_t pool_bytes_in_use;
    uint64_t pinned_alloc_bytes;
    uint64_t graph_captures;
    uint64_t graph_replays;
    uint64_t graph_invalidations;
    uint64_t kernel_launches;
    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    double last_gpu_ms;
    double total_gpu_ms;
} helix_cuda_stats_t;

/* Portable architecture & dispatch policy helpers (unit-tested on all hosts). */
helix_cuda_arch_t helix_cuda_classify_sm(int major, int minor);
const char* helix_cuda_arch_name(helix_cuda_arch_t arch);
const char* helix_cuda_gemm_path_name(helix_cuda_gemm_path_t path);
uint32_t helix_cuda_bucket_batch(uint32_t batch_size);
helix_cuda_gemm_path_t helix_cuda_select_gemm_path(const helix_cuda_caps_t* caps,
                                                   helix_cuda_dtype_t dtype,
                                                   uint32_t m, uint32_t n, uint32_t k);
uint64_t helix_cuda_estimate_paged_kv_bytes(uint32_t n_layers, uint32_t n_kv_heads,
                                            uint32_t head_dim, uint32_t max_tokens,
                                            uint32_t elem_bytes);

/* Runtime hardware & topology queries (honestly return HELIX_ERR_UNSUPPORTED without CUDA). */
helix_status_t helix_cuda_query_caps(int dev_idx, helix_cuda_caps_t* out);
helix_status_t helix_cuda_discover_topology(helix_cuda_topology_t* out);
helix_status_t helix_cuda_get_stats(const helix_bk_ctx_t* ctx, helix_cuda_stats_t* out);

/* Backend registry hooks (routed from src/backend/backend_registry.c). */
helix_status_t helix_cuda_ctx_open(helix_bk_ctx_t** out, char* err, size_t err_cap);
void helix_cuda_ctx_close(helix_bk_ctx_t* ctx);
const char* helix_cuda_ctx_device_name(const helix_bk_ctx_t* ctx);
helix_status_t helix_cuda_buf_alloc(helix_bk_ctx_t* ctx, size_t bytes, helix_bk_buf_t** out);
void helix_cuda_buf_free(helix_bk_ctx_t* ctx, helix_bk_buf_t* buf);
helix_status_t helix_cuda_buf_upload(helix_bk_ctx_t* ctx, helix_bk_buf_t* dst, const void* src, size_t bytes);
helix_status_t helix_cuda_buf_download(helix_bk_ctx_t* ctx, const helix_bk_buf_t* src, void* dst, size_t bytes);
helix_status_t helix_cuda_ctx_sync(helix_bk_ctx_t* ctx);
helix_status_t helix_cuda_gemm_f32(helix_bk_ctx_t* ctx, const float* A, const float* B, float* C,
                                   uint32_t M, uint32_t N, uint32_t K);
helix_status_t helix_cuda_silu_mul_f32(helix_bk_ctx_t* ctx, float* gate, const float* up, uint32_t n);

/* Pinned host buffer pool & CUDA Graph capture/replay API. */
helix_status_t helix_cuda_alloc_pinned(helix_bk_ctx_t* ctx, size_t bytes, void** out_ptr);
void helix_cuda_free_pinned(helix_bk_ctx_t* ctx, void* ptr, size_t bytes);
helix_status_t helix_cuda_graph_begin(helix_bk_ctx_t* ctx, uint64_t key);
helix_status_t helix_cuda_graph_end(helix_bk_ctx_t* ctx, uint64_t key);
helix_status_t helix_cuda_graph_replay(helix_bk_ctx_t* ctx, uint64_t key, int* out_hit);
void helix_cuda_graph_invalidate(helix_bk_ctx_t* ctx, uint64_t key);

/* Native CUDA kernel launchers (implemented in helix_cuda_kernels.cu). */
#ifdef HELIX_HAVE_CUDA
int helix_cu_rmsnorm_f32(const float* x, const float* w, float* out,
                         uint32_t rows, uint32_t cols, float eps, void* stream);
int helix_cu_rope_neox_f32(float* qk, const float* cos_r, const float* sin_r,
                           uint32_t n_heads, uint32_t head_dim, void* stream);
int helix_cu_silu_mul_f32(float* gate, const float* up, uint32_t n, void* stream);
int helix_cu_residual_add_f32(float* x, const float* r, uint32_t n, void* stream);
int helix_cu_kv_store_f16(uint16_t* k_cache, uint16_t* v_cache,
                          const float* k_in, const float* v_in,
                          uint32_t pos, uint32_t kv_dim, void* stream);
int helix_cu_q4k_matvec(const uint8_t* w, const float* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream);
int helix_cu_q6k_matvec(const uint8_t* w, const float* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream);
int helix_cu_q8_0_matvec(const uint8_t* w, const float* x, float* y,
                         uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream);
int helix_cu_gqa_attn_f32(const float* q, const float* k_cache, const float* v_cache,
                          float* out, int n_heads, int n_kv_heads, int head_dim,
                          int seq_len, int max_ctx, float scale, void* stream);
int helix_cu_paged_gqa_attn_f16(const float* q,
                                const uint16_t* const* k_pages,
                                const uint16_t* const* v_pages,
                                float* out, int n_heads, int n_kv_heads, int head_dim,
                                int seq_len, int block_tokens, float scale, void* stream);
int helix_cu_moe_topk_softmax_f32(const float* logits, int n_experts, int top_k,
                                  int* out_idx, float* out_w, int renorm, void* stream);
#endif

#ifdef __cplusplus
}
#endif

#endif /* HELIX_CUDA_BACKEND_H */