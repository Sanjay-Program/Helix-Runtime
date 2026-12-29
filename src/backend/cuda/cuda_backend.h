#ifndef HELIX_CUDA_BACKEND_H
#define HELIX_CUDA_BACKEND_H

#include "../backend.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_CUDA_ARCH_UNKNOWN   = 0,
    HELIX_CUDA_ARCH_AMPERE    = 1, /* SM 8.0 / 8.6 */
    HELIX_CUDA_ARCH_ADA       = 2, /* SM 8.9 */
    HELIX_CUDA_ARCH_HOPPER    = 3, /* SM 9.0 */
    HELIX_CUDA_ARCH_BLACKWELL = 4  /* SM 10.0 / 12.0 */
} helix_cuda_arch_t;

typedef struct {
    int device_index;
    int major;
    int minor;
    helix_cuda_arch_t arch;
    int sm_count;
    int warp_size;
    size_t shared_mem_per_block;
    size_t l2_cache_bytes;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    double peak_bw_gbps;
    int has_tf32;
    int has_bf16;
    int has_fp8;       /* SM 8.9+ */
    int has_tma;       /* SM 9.0+ */
    int has_nvfp4;     /* SM 10.0+ */
    int has_graphs;
    char name[128];
} helix_cuda_caps_t;

typedef struct {
    uint64_t graph_captures;
    uint64_t graph_replays;
    uint64_t kernel_launches;
    double last_gpu_ms;
} helix_cuda_stats_t;

helix_cuda_arch_t helix_cuda_classify_sm(int major, int minor);
const char* helix_cuda_arch_name(helix_cuda_arch_t arch);

/* Populates real GPU caps on CUDA-enabled builds; returns HELIX_ERR_UNSUPPORTED otherwise. */
helix_status_t helix_cuda_query_caps(int dev_idx, helix_cuda_caps_t* out);

/* Native CUDA kernel launchers (implemented in helix_cuda_kernels.cu). */
#ifdef HELIX_HAVE_CUDA
int helix_cu_rmsnorm_f32(const float* x, const float* w, float* out,
                         uint32_t rows, uint32_t cols, float eps, void* stream);
int helix_cu_rope_neox_f32(float* qk, const float* cos_r, const float* sin_r,
                           uint32_t n_heads, uint32_t head_dim, void* stream);
int helix_cu_silu_mul_f32(float* gate, const float* up, uint32_t n, void* stream);
int helix_cu_q4k_matvec(const uint8_t* w, const float* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream);
int helix_cu_q6k_matvec(const uint8_t* w, const float* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_tok, void* stream);
int helix_cu_gqa_attn_f32(const float* q, const float* k_cache, const float* v_cache,
                          float* out, int n_heads, int n_kv_heads, int head_dim,
                          int seq_len, int max_ctx, float scale, void* stream);
#endif

#ifdef __cplusplus
}
#endif

#endif /* HELIX_CUDA_BACKEND_H */
