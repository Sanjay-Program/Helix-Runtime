#ifndef HELIX_BACKEND_H
#define HELIX_BACKEND_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_DEV_CPU    = 0,
    HELIX_DEV_IGPU   = 1,
    HELIX_DEV_DGPU   = 2,
    HELIX_DEV_OTHER  = 3
} helix_dev_type_t;

typedef enum {
    HELIX_BK_AUTO   = 0,
    HELIX_BK_CPU    = 1,
    HELIX_BK_VULKAN = 2,
    HELIX_BK_CUDA   = 3,
    HELIX_BK_ROCM   = 4,
    HELIX_BK_INTEL  = 5
} helix_bk_id_t;

#define HELIX_BK_CAP_F32_GEMM    (1u << 0)
#define HELIX_BK_CAP_F32_SILU    (1u << 1)
#define HELIX_BK_CAP_Q4K_NATIVE  (1u << 2)
#define HELIX_BK_CAP_Q6K_NATIVE  (1u << 3)
#define HELIX_BK_CAP_KV_CACHE    (1u << 4)
#define HELIX_BK_CAP_ATTENTION   (1u << 5)
#define HELIX_BK_CAP_UNIFIED_MEM (1u << 6)
#define HELIX_BK_CAP_CONT_BATCH  (1u << 7)

typedef struct {
    helix_bk_id_t id;
    const char* name;
    int available;
    int priority;               /* higher = preferred when eligible */
    helix_dev_type_t dev_type;
    char device_name[128];
    char driver_info[128];
    char api_version[32];
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t mem_total_bytes;
    uint64_t mem_free_bytes;
    int mem_is_shared;          /* 1 for integrated GPUs sharing system RAM */
    uint32_t caps;
    char reason[192];
} helix_bk_info_t;

typedef struct helix_bk_buf helix_bk_buf_t;
typedef struct helix_bk_ctx helix_bk_ctx_t;

const char* helix_bk_name(helix_bk_id_t id);
helix_bk_id_t helix_bk_parse(const char* name);

/* Runtime hardware discovery (never fabricates GPU names or memory). */
size_t helix_bk_discover(helix_bk_info_t* out, size_t cap);
helix_status_t helix_bk_get_info(helix_bk_id_t id, helix_bk_info_t* out);

/* Automatic hardware-adaptive backend selection.
 * Writes selection rationale into `out_reason`. */
helix_bk_id_t helix_bk_select_auto(int low_memory, char* out_reason, size_t reason_cap);

/* Real backend execution context (CPU or Vulkan compute GPU). */
helix_status_t helix_bk_open(helix_bk_id_t id, helix_bk_ctx_t** out, char* err, size_t err_cap);
void helix_bk_close(helix_bk_ctx_t* ctx);
helix_bk_id_t helix_bk_ctx_id(const helix_bk_ctx_t* ctx);
const char* helix_bk_ctx_device_name(const helix_bk_ctx_t* ctx);

/* Buffer allocation, host<->device transfers, sync (returns error cleanly if unsupported). */
helix_status_t helix_bk_alloc(helix_bk_ctx_t* ctx, size_t bytes, helix_bk_buf_t** out);
void helix_bk_free(helix_bk_ctx_t* ctx, helix_bk_buf_t* buf);
helix_status_t helix_bk_upload(helix_bk_ctx_t* ctx, helix_bk_buf_t* dst, const void* src, size_t bytes);
helix_status_t helix_bk_download(helix_bk_ctx_t* ctx, const helix_bk_buf_t* src, void* dst, size_t bytes);
helix_status_t helix_bk_sync(helix_bk_ctx_t* ctx);

/* Compute kernels executed on actual device (CPU or Vulkan GPU):
 * C[M, N] = A[M, K] * B[K, N]  (row-major F32) */
helix_status_t helix_bk_gemm_f32(helix_bk_ctx_t* ctx,
                                 const float* A, const float* B, float* C,
                                 uint32_t M, uint32_t N, uint32_t K);
/* Fused SwiGLU: gate[i] = silu(gate[i]) * up[i]  for i in [0, n) */
helix_status_t helix_bk_silu_mul_f32(helix_bk_ctx_t* ctx,
                                     float* gate, const float* up, uint32_t n);

/* Backend-specific probes/factories (internal). */
int helix_cpu_bk_probe(helix_bk_info_t* out);
int helix_vk_bk_probe(helix_bk_info_t* out);
int helix_cuda_bk_probe(helix_bk_info_t* out);
int helix_rocm_bk_probe(helix_bk_info_t* out);
int helix_intel_bk_probe(helix_bk_info_t* out);

helix_status_t helix_vk_ctx_open(helix_bk_ctx_t** out, char* err, size_t err_cap);
void helix_vk_ctx_close(helix_bk_ctx_t* ctx);
helix_status_t helix_vk_buf_alloc(helix_bk_ctx_t* ctx, size_t bytes, helix_bk_buf_t** out);
void helix_vk_buf_free(helix_bk_ctx_t* ctx, helix_bk_buf_t* buf);
helix_status_t helix_vk_buf_upload(helix_bk_ctx_t* ctx, helix_bk_buf_t* dst, const void* src, size_t bytes);
helix_status_t helix_vk_buf_download(helix_bk_ctx_t* ctx, const helix_bk_buf_t* src, void* dst, size_t bytes);
helix_status_t helix_vk_gemm_f32(helix_bk_ctx_t* ctx, const float* A, const float* B, float* C,
                                 uint32_t M, uint32_t N, uint32_t K);
helix_status_t helix_vk_silu_mul_f32(helix_bk_ctx_t* ctx, float* gate, const float* up, uint32_t n);
const char* helix_vk_ctx_device_name(const helix_bk_ctx_t* ctx);

/* Helix 4.5: Persistent quantized GPU weight buffers + reusable scratch dispatch.
 * ggml_type supports BDNA_GGML_TYPE_Q4_K (12), BDNA_GGML_TYPE_Q6_K (14), BDNA_GGML_TYPE_Q8_0 (8). */
/* Helix 5.0 Milestone B.2: Multi-op command-buffer batching + rich telemetry. */
#define HELIX_VK_MAX_BATCH_OPS 4

typedef struct {
    uint32_t ggml_type;
    helix_bk_buf_t* w_buf;
    float* y;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_tok;
} helix_vk_qop_t;

typedef struct {
    uint64_t ops;
    uint64_t submits;
    uint64_t fences;
    uint64_t upload_bytes;
    uint64_t download_bytes;
    uint64_t alloc_count;
    uint64_t persist_bytes;
    double dispatch_ms;
    double xfer_ms;
    uint64_t dedicated_vram_bytes;
    uint64_t shared_heap_bytes;
    int ext_mem_host;
    int ext_mem_budget;
    int ext_push_desc;
    int ext_timeline_sem;
    int dev_lost;
} helix_vk_perf_v2_t;

int helix_vk_quant_supported(uint32_t ggml_type);
int helix_vk_device_count(void);
int helix_vk_ctx_device_lost(const helix_bk_ctx_t* ctx);
void helix_vk_inject_device_lost(helix_bk_ctx_t* ctx); /* fault-injection test hook */
helix_status_t helix_vk_alloc_scratch(helix_bk_ctx_t* ctx, size_t max_x_bytes, size_t max_y_bytes);
helix_status_t helix_vk_upload_persist(helix_bk_ctx_t* ctx, const void* src, size_t bytes,
                                     helix_bk_buf_t** out);
helix_status_t helix_vk_qmatmul_persist(helix_bk_ctx_t* ctx, uint32_t ggml_type,
                                        helix_bk_buf_t* w_buf,
                                        const float* x, float* y,
                                        uint32_t rows, uint32_t cols, uint32_t n_tok);
/* Records up to HELIX_VK_MAX_BATCH_OPS independent quantized projections sharing
 * input `x` into ONE command buffer submit + ONE fence wait + ONE x upload. */
helix_status_t helix_vk_qmatmul_batch_same_x(helix_bk_ctx_t* ctx,
                                             const float* x, size_t x_bytes,
                                             const helix_vk_qop_t* ops, uint32_t n_ops);
/* One-shot quantized matmul helper (used by unit tests). */
helix_status_t helix_vk_qmatmul(helix_bk_ctx_t* ctx, uint32_t ggml_type,
                                const void* w_raw, size_t w_bytes,
                                const float* x, float* y,
                                uint32_t rows, uint32_t cols, uint32_t n_tok);
void helix_vk_perf_reset(helix_bk_ctx_t* ctx);
void helix_vk_perf_stats(const helix_bk_ctx_t* ctx, uint64_t* out_ops,
                         double* out_dispatch_ms, double* out_xfer_ms,
                         uint64_t* out_persist_bytes);
void helix_vk_perf_stats_v2(const helix_bk_ctx_t* ctx, helix_vk_perf_v2_t* out);

/* Helix Milestone H: Real GPU RMSNorm and NeoX RoPE F32 kernels (verified on hardware). */
helix_status_t helix_vk_rmsnorm_f32(helix_bk_ctx_t* ctx,
                                    const float* x, const float* w, float* out,
                                    uint32_t rows, uint32_t cols, float eps);
helix_status_t helix_vk_rope_neox_f32(helix_bk_ctx_t* ctx,
                                      float* qk, const float* cos_row, const float* sin_row,
                                      uint32_t n_heads, uint32_t head_dim);

/* Helix 5.1 Phase 4: Fused intra-command-buffer GPU SwiGLU FFN chain:
 *   gate(x), up(x) -> VkMemoryBarrier -> silu_mul -> VkMemoryBarrier -> down(h)
 * Runs ALL 4 GPU dispatches in ONE vkQueueSubmit + ONE vkWaitForFences with
 * ZERO host round-trips for intermediate gate/up buffers! */
helix_status_t helix_vk_ffn_swiglu_chain(helix_bk_ctx_t* ctx,
                                         const float* x, uint32_t hidden, uint32_t inter, uint32_t n_tok,
                                         uint32_t gate_type, helix_bk_buf_t* w_gate,
                                         uint32_t up_type,   helix_bk_buf_t* w_up,
                                         uint32_t down_type, helix_bk_buf_t* w_down,
                                         float* out);

/* Helix 5.2 Phase 9: Fused RMSNorm + {Q,K,V} chain and RMSNorm + SwiGLU FFN chain
 * (all intermediate tensors stay strictly GPU-resident inside ONE submit + ONE fence!). */
helix_status_t helix_vk_rmsnorm_qkv_chain(helix_bk_ctx_t* ctx,
                                          const float* x, helix_bk_buf_t* w_norm, float eps,
                                          uint32_t hidden, uint32_t n_tok,
                                          const helix_vk_qop_t* qkv_ops, uint32_t n_ops);
helix_status_t helix_vk_rmsnorm_ffn_chain(helix_bk_ctx_t* ctx,
                                          const float* x, helix_bk_buf_t* w_norm, float eps,
                                          uint32_t hidden, uint32_t inter, uint32_t n_tok,
                                          uint32_t gate_type, helix_bk_buf_t* w_gate,
                                          uint32_t up_type,   helix_bk_buf_t* w_up,
                                          uint32_t down_type, helix_bk_buf_t* w_down,
                                          float* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_BACKEND_H */
