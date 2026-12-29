#include "cuda_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HELIX_HAVE_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

/* ==========================================================================
 * Portable CUDA Architecture & Kernel Dispatch Policy (compiled everywhere)
 * ========================================================================== */

helix_cuda_arch_t helix_cuda_classify_sm(int major, int minor) {
    if (major >= 10) return HELIX_CUDA_ARCH_BLACKWELL;
    if (major == 9)  return HELIX_CUDA_ARCH_HOPPER;
    if (major == 8 && minor >= 9) return HELIX_CUDA_ARCH_ADA;
    if (major == 8)  return HELIX_CUDA_ARCH_AMPERE;
    return HELIX_CUDA_ARCH_UNKNOWN;
}

const char* helix_cuda_arch_name(helix_cuda_arch_t arch) {
    switch (arch) {
        case HELIX_CUDA_ARCH_AMPERE:    return "Ampere";
        case HELIX_CUDA_ARCH_ADA:       return "Ada Lovelace";
        case HELIX_CUDA_ARCH_HOPPER:    return "Hopper";
        case HELIX_CUDA_ARCH_BLACKWELL: return "Blackwell";
        default:                        return "unknown";
    }
}

const char* helix_cuda_gemm_path_name(helix_cuda_gemm_path_t path) {
    switch (path) {
        case HELIX_CUDA_GEMM_CUBLAS_F32:   return "cublas_f32";
        case HELIX_CUDA_GEMM_CUBLAS_TF32:  return "cublas_tf32";
        case HELIX_CUDA_GEMM_CUBLAS_FP16:  return "cublas_fp16";
        case HELIX_CUDA_GEMM_CUBLAS_BF16:  return "cublas_bf16";
        case HELIX_CUDA_GEMM_CUBLASLT_FP8: return "cublaslt_fp8";
        case HELIX_CUDA_GEMM_NVFP4_TC:     return "nvfp4_tc";
        case HELIX_CUDA_GEMM_WARP_Q4K:     return "warp_q4k";
        case HELIX_CUDA_GEMM_WARP_Q6K:     return "warp_q6k";
        case HELIX_CUDA_GEMM_WARP_Q8_0:    return "warp_q8_0";
        default:                           return "unsupported";
    }
}

/* Stable CUDA Graph batch buckets to minimize recapture across concurrent requests. */
uint32_t helix_cuda_bucket_batch(uint32_t batch_size) {
    static const uint32_t k_buckets[] = { 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128 };
    for (size_t i = 0; i < sizeof(k_buckets) / sizeof(k_buckets[0]); i++) {
        if (batch_size <= k_buckets[i]) return k_buckets[i];
    }
    return ((batch_size + 63u) / 64u) * 64u;
}

helix_cuda_gemm_path_t helix_cuda_select_gemm_path(const helix_cuda_caps_t* caps,
                                                   helix_cuda_dtype_t dtype,
                                                   uint32_t m, uint32_t n, uint32_t k) {
    if (!caps || m == 0 || n == 0 || k == 0) return HELIX_CUDA_GEMM_UNSUPPORTED;
    switch (dtype) {
        case HELIX_CUDA_DTYPE_Q4K:   return HELIX_CUDA_GEMM_WARP_Q4K;
        case HELIX_CUDA_DTYPE_Q6K:   return HELIX_CUDA_GEMM_WARP_Q6K;
        case HELIX_CUDA_DTYPE_Q8_0:  return HELIX_CUDA_GEMM_WARP_Q8_0;
        case HELIX_CUDA_DTYPE_NVFP4:
            return caps->has_nvfp4 ? HELIX_CUDA_GEMM_NVFP4_TC : HELIX_CUDA_GEMM_UNSUPPORTED;
        case HELIX_CUDA_DTYPE_FP8:
            return (caps->has_fp8 && m >= 16) ? HELIX_CUDA_GEMM_CUBLASLT_FP8
                                              : HELIX_CUDA_GEMM_UNSUPPORTED;
        case HELIX_CUDA_DTYPE_BF16:
            return caps->has_bf16 ? HELIX_CUDA_GEMM_CUBLAS_BF16 : HELIX_CUDA_GEMM_UNSUPPORTED;
        case HELIX_CUDA_DTYPE_F16:
            return HELIX_CUDA_GEMM_CUBLAS_FP16;
        case HELIX_CUDA_DTYPE_F32:
            if (caps->has_tf32 && m >= 16 && n >= 16 && k >= 16)
                return HELIX_CUDA_GEMM_CUBLAS_TF32;
            return HELIX_CUDA_GEMM_CUBLAS_F32;
        default:
            return HELIX_CUDA_GEMM_UNSUPPORTED;
    }
}

uint64_t helix_cuda_estimate_paged_kv_bytes(uint32_t n_layers, uint32_t n_kv_heads,
                                            uint32_t head_dim, uint32_t max_tokens,
                                            uint32_t elem_bytes) {
    /* 2 * n_layers * n_kv_heads * head_dim * max_tokens * elem_bytes (overflow-safe) */
    uint64_t a = (uint64_t)n_layers * (uint64_t)n_kv_heads;
    uint64_t b = (uint64_t)head_dim * (uint64_t)max_tokens;
    if (a == 0 || b == 0 || elem_bytes == 0) return 0;
    if (a > UINT64_MAX / b) return UINT64_MAX;
    uint64_t ab = a * b;
    uint64_t mult = 2ULL * (uint64_t)elem_bytes;
    if (ab > UINT64_MAX / mult) return UINT64_MAX;
    return ab * mult;
}

/* ==========================================================================
 * Real CUDA Device / Context / Pool / Graph / Kernel Engine
 * (Strictly guarded by HELIX_HAVE_CUDA; NEVER fakes GPU execution.)
 * ========================================================================== */

#ifdef HELIX_HAVE_CUDA

#define HELIX_CUDA_POOL_SLOTS 64

typedef struct {
    void* ptr;
    size_t bytes;
    int in_use;
} cuda_pool_slot_t;

typedef struct {
    uint64_t key;
    int valid;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
} cuda_graph_slot_t;

typedef struct {
    int dev_idx;
    char dev_name[128];
    helix_cuda_caps_t caps;
    cudaStream_t stream;
    cudaEvent_t ev_start;
    cudaEvent_t ev_stop;
    cublasHandle_t cublas;
    int capturing;
    uint64_t capturing_key;
    cuda_pool_slot_t pool[HELIX_CUDA_POOL_SLOTS];
    cuda_graph_slot_t graphs[HELIX_CUDA_MAX_GRAPHS];
    helix_cuda_stats_t stats;
} cuda_state_t;

struct helix_bk_ctx_cu {
    helix_bk_id_t id;
    char dev_name[128];
    cuda_state_t* cu;
};

struct helix_bk_buf_cu {
    void* ptr;
    size_t bytes;
    int is_vk;
    void* vk_buf;
    void* vk_mem;
    int from_pool;
};

static double estimate_bw_gbps(int mem_clock_khz, int bus_width_bits) {
    if (mem_clock_khz <= 0 || bus_width_bits <= 0) return 0.0;
    /* DDR effective: 2 * clock(Hz) * (bus_width / 8) / 1e9 */
    return 2.0 * ((double)mem_clock_khz * 1e3) * ((double)bus_width_bits / 8.0) / 1e9;
}

static void pool_release_all(cuda_state_t* s) {
    for (int i = 0; i < HELIX_CUDA_POOL_SLOTS; i++) {
        if (s->pool[i].ptr) {
            cudaFree(s->pool[i].ptr);
            s->pool[i].ptr = NULL;
            s->pool[i].bytes = 0;
            s->pool[i].in_use = 0;
        }
    }
    s->stats.pool_bytes_reserved = 0;
    s->stats.pool_bytes_in_use = 0;
}

static void graphs_release_all(cuda_state_t* s) {
    for (int i = 0; i < HELIX_CUDA_MAX_GRAPHS; i++) {
        if (s->graphs[i].exec)  cudaGraphExecDestroy(s->graphs[i].exec);
        if (s->graphs[i].graph) cudaGraphDestroy(s->graphs[i].graph);
        memset(&s->graphs[i], 0, sizeof(s->graphs[i]));
    }
}

helix_status_t helix_cuda_query_caps(int dev_idx, helix_cuda_caps_t* out) {
    if (!out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev_idx < 0 || dev_idx >= count)
        return HELIX_ERR_UNSUPPORTED;
    struct cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev_idx) != cudaSuccess) return HELIX_ERR_IO;
    size_t free_b = 0, total_b = 0;
    (void)cudaSetDevice(dev_idx);
    (void)cudaMemGetInfo(&free_b, &total_b);

    out->device_index = dev_idx;
    out->major = prop.major;
    out->minor = prop.minor;
    out->arch = helix_cuda_classify_sm(prop.major, prop.minor);
    out->sm_count = prop.multiProcessorCount;
    out->warp_size = prop.warpSize;
    out->shared_mem_per_block = prop.sharedMemPerBlock;
    out->shared_mem_per_sm = prop.sharedMemPerMultiprocessor;
    out->l2_cache_bytes = (size_t)prop.l2CacheSize;
    out->total_vram_bytes = (uint64_t)(total_b ? total_b : prop.totalGlobalMem);
    out->free_vram_bytes = (uint64_t)free_b;
    out->peak_bw_gbps = estimate_bw_gbps(prop.memoryClockRate, prop.memoryBusWidth);
    out->has_tf32 = (prop.major >= 8);
    out->has_bf16 = (prop.major >= 8);
    out->has_fp8  = (prop.major > 8) || (prop.major == 8 && prop.minor >= 9);
    out->has_tma  = (prop.major >= 9);
    out->has_nvfp4 = (prop.major >= 10);
    out->has_graphs = (prop.major >= 7);
    snprintf(out->pci_bus_id, sizeof(out->pci_bus_id), "%04x:%02x:%02x.0",
             prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
    snprintf(out->name, sizeof(out->name), "%.127s", prop.name);
    return HELIX_OK;
}

helix_status_t helix_cuda_discover_topology(helix_cuda_topology_t* out) {
    if (!out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
        return HELIX_ERR_UNSUPPORTED;
    if (count > HELIX_CUDA_MAX_DEVICES) count = HELIX_CUDA_MAX_DEVICES;
    out->device_count = count;
    out->all_same_arch = 1;
    helix_cuda_arch_t first_arch = HELIX_CUDA_ARCH_UNKNOWN;
    for (int i = 0; i < count; i++) {
        helix_cuda_caps_t c;
        if (helix_cuda_query_caps(i, &c) == HELIX_OK) {
            out->total_vram_bytes[i] = c.total_vram_bytes;
            if (i == 0) first_arch = c.arch;
            else if (c.arch != first_arch) out->all_same_arch = 0;
        }
        for (int j = 0; j < count; j++) {
            if (i == j) { out->p2p_matrix[i][j] = 1; continue; }
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, i, j) == cudaSuccess && can)
                out->p2p_matrix[i][j] = 1;
        }
    }
    return HELIX_OK;
}

helix_status_t helix_cuda_ctx_open(helix_bk_ctx_t** out, char* err, size_t err_cap) {
    if (!out) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_cuda_caps_t caps;
    helix_status_t st = helix_cuda_query_caps(0, &caps);
    if (st != HELIX_OK) {
        if (err && err_cap) snprintf(err, err_cap, "no CUDA device available");
        return st;
    }
    struct helix_bk_ctx_cu* c = (struct helix_bk_ctx_cu*)calloc(1, sizeof(*c));
    cuda_state_t* s = (cuda_state_t*)calloc(1, sizeof(*s));
    if (!c || !s) { free(c); free(s); return HELIX_ERR_NOMEM; }

    s->dev_idx = 0;
    s->caps = caps;
    snprintf(s->dev_name, sizeof(s->dev_name), "%s", caps.name);
    if (cudaSetDevice(0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&s->ev_start) != cudaSuccess ||
        cudaEventCreate(&s->ev_stop) != cudaSuccess ||
        cublasCreate(&s->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(s->cublas, s->stream) != CUBLAS_STATUS_SUCCESS) {
        if (err && err_cap) snprintf(err, err_cap, "CUDA stream/cuBLAS init failed");
        if (s->cublas) cublasDestroy(s->cublas);
        if (s->ev_stop) cudaEventDestroy(s->ev_stop);
        if (s->ev_start) cudaEventDestroy(s->ev_start);
        if (s->stream) cudaStreamDestroy(s->stream);
        free(s); free(c);
        return HELIX_ERR_IO;
    }
    if (caps.has_tf32)
        (void)cublasSetMathMode(s->cublas, CUBLAS_TF32_TENSOR_OP_MATH);

    c->id = HELIX_BK_CUDA;
    snprintf(c->dev_name, sizeof(c->dev_name), "%s", caps.name);
    c->cu = s;
    *out = (helix_bk_ctx_t*)c;
    return HELIX_OK;
}

void helix_cuda_ctx_close(helix_bk_ctx_t* ctx) {
    if (!ctx) return;
    struct helix_bk_ctx_cu* c = (struct helix_bk_ctx_cu*)ctx;
    cuda_state_t* s = c->cu;
    if (s) {
        (void)cudaStreamSynchronize(s->stream);
        graphs_release_all(s);
        pool_release_all(s);
        if (s->cublas) cublasDestroy(s->cublas);
        if (s->ev_stop) cudaEventDestroy(s->ev_stop);
        if (s->ev_start) cudaEventDestroy(s->ev_start);
        if (s->stream) cudaStreamDestroy(s->stream);
        free(s);
    }
    free(c);
}

const char* helix_cuda_ctx_device_name(const helix_bk_ctx_t* ctx) {
    if (!ctx) return "none";
    return ((const struct helix_bk_ctx_cu*)ctx)->dev_name;
}

helix_status_t helix_cuda_buf_alloc(helix_bk_ctx_t* ctx, size_t bytes, helix_bk_buf_t** out) {
    if (!ctx || !out || bytes == 0) return HELIX_ERR_INVALID;
    *out = NULL;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s) return HELIX_ERR_INVALID;
    size_t aligned = (bytes + 255u) & ~(size_t)255u;

    /* First check reusable device pool (best-fit up to 2x requested). */
    int best = -1;
    for (int i = 0; i < HELIX_CUDA_POOL_SLOTS; i++) {
        if (!s->pool[i].in_use && s->pool[i].ptr &&
            s->pool[i].bytes >= aligned && s->pool[i].bytes <= aligned * 2u) {
            if (best < 0 || s->pool[i].bytes < s->pool[best].bytes) best = i;
        }
    }
    struct helix_bk_buf_cu* b = (struct helix_bk_buf_cu*)calloc(1, sizeof(*b));
    if (!b) return HELIX_ERR_NOMEM;
    if (best >= 0) {
        s->pool[best].in_use = 1;
        s->stats.pool_alloc_hits++;
        s->stats.pool_bytes_in_use += s->pool[best].bytes;
        b->ptr = s->pool[best].ptr;
        b->bytes = s->pool[best].bytes;
        b->from_pool = 1;
        *out = (helix_bk_buf_t*)b;
        return HELIX_OK;
    }

    void* ptr = NULL;
    if (cudaMalloc(&ptr, aligned) != cudaSuccess || !ptr) {
        free(b);
        return HELIX_ERR_NOMEM;
    }
    s->stats.pool_alloc_misses++;
    s->stats.pool_bytes_reserved += aligned;
    s->stats.pool_bytes_in_use += aligned;
    int stored = 0;
    for (int i = 0; i < HELIX_CUDA_POOL_SLOTS; i++) {
        if (!s->pool[i].ptr) {
            s->pool[i].ptr = ptr;
            s->pool[i].bytes = aligned;
            s->pool[i].in_use = 1;
            stored = 1;
            break;
        }
    }
    b->ptr = ptr;
    b->bytes = aligned;
    b->from_pool = stored;
    *out = (helix_bk_buf_t*)b;
    return HELIX_OK;
}

void helix_cuda_buf_free(helix_bk_ctx_t* ctx, helix_bk_buf_t* buf) {
    if (!buf) return;
    struct helix_bk_buf_cu* b = (struct helix_bk_buf_cu*)buf;
    if (ctx) {
        cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
        if (s && b->from_pool) {
            for (int i = 0; i < HELIX_CUDA_POOL_SLOTS; i++) {
                if (s->pool[i].ptr == b->ptr) {
                    s->pool[i].in_use = 0;
                    if (s->stats.pool_bytes_in_use >= s->pool[i].bytes)
                        s->stats.pool_bytes_in_use -= s->pool[i].bytes;
                    free(b);
                    return;
                }
            }
        }
        if (s && s->stats.pool_bytes_reserved >= b->bytes)
            s->stats.pool_bytes_reserved -= b->bytes;
        if (s && s->stats.pool_bytes_in_use >= b->bytes)
            s->stats.pool_bytes_in_use -= b->bytes;
    }
    if (b->ptr) cudaFree(b->ptr);
    free(b);
}

helix_status_t helix_cuda_buf_upload(helix_bk_ctx_t* ctx, helix_bk_buf_t* dst, const void* src, size_t bytes) {
    if (!ctx || !dst || !src) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    struct helix_bk_buf_cu* b = (struct helix_bk_buf_cu*)dst;
    if (!s || bytes > b->bytes) return HELIX_ERR_INVALID;
    if (cudaMemcpyAsync(b->ptr, src, bytes, cudaMemcpyHostToDevice, s->stream) != cudaSuccess)
        return HELIX_ERR_IO;
    s->stats.h2d_bytes += bytes;
    return HELIX_OK;
}

helix_status_t helix_cuda_buf_download(helix_bk_ctx_t* ctx, const helix_bk_buf_t* src, void* dst, size_t bytes) {
    if (!ctx || !src || !dst) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    const struct helix_bk_buf_cu* b = (const struct helix_bk_buf_cu*)src;
    if (!s || bytes > b->bytes) return HELIX_ERR_INVALID;
    if (cudaMemcpyAsync(dst, b->ptr, bytes, cudaMemcpyDeviceToHost, s->stream) != cudaSuccess ||
        cudaStreamSynchronize(s->stream) != cudaSuccess)
        return HELIX_ERR_IO;
    s->stats.d2h_bytes += bytes;
    return HELIX_OK;
}

helix_status_t helix_cuda_ctx_sync(helix_bk_ctx_t* ctx) {
    if (!ctx) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    return (s && cudaStreamSynchronize(s->stream) == cudaSuccess) ? HELIX_OK : HELIX_ERR_IO;
}

helix_status_t helix_cuda_gemm_f32(helix_bk_ctx_t* ctx, const float* A, const float* B, float* C,
                                   uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !A || !B || !C || !M || !N || !K) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s) return HELIX_ERR_INVALID;
    helix_bk_buf_t *ba = NULL, *bb = NULL, *bc = NULL;
    size_t sa = (size_t)M * K * sizeof(float);
    size_t sb = (size_t)K * N * sizeof(float);
    size_t sc = (size_t)M * N * sizeof(float);
    if (helix_cuda_buf_alloc(ctx, sa, &ba) != HELIX_OK ||
        helix_cuda_buf_alloc(ctx, sb, &bb) != HELIX_OK ||
        helix_cuda_buf_alloc(ctx, sc, &bc) != HELIX_OK) {
        helix_cuda_buf_free(ctx, ba); helix_cuda_buf_free(ctx, bb); helix_cuda_buf_free(ctx, bc);
        return HELIX_ERR_NOMEM;
    }
    helix_status_t st = helix_cuda_buf_upload(ctx, ba, A, sa);
    if (st == HELIX_OK) st = helix_cuda_buf_upload(ctx, bb, B, sb);
    if (st == HELIX_OK) {
        /* Row-major C[M,N] = A[M,K] * B[K,N] via col-major C^T[N,M] = B^T[N,K] * A^T[K,M]. */
        const float alpha = 1.0f, beta = 0.0f;
        (void)cudaEventRecord(s->ev_start, s->stream);
        cublasStatus_t cs = cublasSgemm(
            s->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            (int)N, (int)M, (int)K, &alpha,
            (const float*)((struct helix_bk_buf_cu*)bb)->ptr, (int)N,
            (const float*)((struct helix_bk_buf_cu*)ba)->ptr, (int)K,
            &beta,
            (float*)((struct helix_bk_buf_cu*)bc)->ptr, (int)N);
        (void)cudaEventRecord(s->ev_stop, s->stream);
        if (cs != CUBLAS_STATUS_SUCCESS) st = HELIX_ERR_IO;
        else {
            s->stats.kernel_launches++;
            st = helix_cuda_buf_download(ctx, bc, C, sc);
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, s->ev_start, s->ev_stop) == cudaSuccess) {
                s->stats.last_gpu_ms = (double)ms;
                s->stats.total_gpu_ms += (double)ms;
            }
        }
    }
    helix_cuda_buf_free(ctx, ba); helix_cuda_buf_free(ctx, bb); helix_cuda_buf_free(ctx, bc);
    return st;
}

helix_status_t helix_cuda_silu_mul_f32(helix_bk_ctx_t* ctx, float* gate, const float* up, uint32_t n) {
    if (!ctx || !gate || !up || !n) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s) return HELIX_ERR_INVALID;
    helix_bk_buf_t *bg = NULL, *bu = NULL;
    size_t sz = (size_t)n * sizeof(float);
    if (helix_cuda_buf_alloc(ctx, sz, &bg) != HELIX_OK ||
        helix_cuda_buf_alloc(ctx, sz, &bu) != HELIX_OK) {
        helix_cuda_buf_free(ctx, bg); helix_cuda_buf_free(ctx, bu);
        return HELIX_ERR_NOMEM;
    }
    helix_status_t st = helix_cuda_buf_upload(ctx, bg, gate, sz);
    if (st == HELIX_OK) st = helix_cuda_buf_upload(ctx, bu, up, sz);
    if (st == HELIX_OK) {
        int rc = helix_cu_silu_mul_f32(
            (float*)((struct helix_bk_buf_cu*)bg)->ptr,
            (const float*)((struct helix_bk_buf_cu*)bu)->ptr, n, s->stream);
        s->stats.kernel_launches++;
        st = (rc == 0) ? helix_cuda_buf_download(ctx, bg, gate, sz) : HELIX_ERR_IO;
    }
    helix_cuda_buf_free(ctx, bg); helix_cuda_buf_free(ctx, bu);
    return st;
}

helix_status_t helix_cuda_alloc_pinned(helix_bk_ctx_t* ctx, size_t bytes, void** out_ptr) {
    if (!ctx || !out_ptr || bytes == 0) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (cudaMallocHost(out_ptr, bytes) != cudaSuccess) return HELIX_ERR_NOMEM;
    s->stats.pinned_alloc_bytes += bytes;
    return HELIX_OK;
}

void helix_cuda_free_pinned(helix_bk_ctx_t* ctx, void* ptr, size_t bytes) {
    if (!ptr) return;
    if (ctx) {
        cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
        if (s && s->stats.pinned_alloc_bytes >= bytes) s->stats.pinned_alloc_bytes -= bytes;
    }
    cudaFreeHost(ptr);
}

helix_status_t helix_cuda_graph_begin(helix_bk_ctx_t* ctx, uint64_t key) {
    if (!ctx) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s || !s->caps.has_graphs || s->capturing) return HELIX_ERR_INVALID;
    if (cudaStreamBeginCapture(s->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
        return HELIX_ERR_IO;
    s->capturing = 1;
    s->capturing_key = key;
    return HELIX_OK;
}

helix_status_t helix_cuda_graph_end(helix_bk_ctx_t* ctx, uint64_t key) {
    if (!ctx) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s || !s->capturing || s->capturing_key != key) return HELIX_ERR_INVALID;
    s->capturing = 0;
    cudaGraph_t g = NULL;
    if (cudaStreamEndCapture(s->stream, &g) != cudaSuccess || !g) return HELIX_ERR_IO;
    cudaGraphExec_t exec = NULL;
    if (cudaGraphInstantiate(&exec, g, NULL, NULL, 0) != cudaSuccess || !exec) {
        cudaGraphDestroy(g);
        return HELIX_ERR_IO;
    }
    int slot = -1;
    for (int i = 0; i < HELIX_CUDA_MAX_GRAPHS; i++) {
        if (s->graphs[i].valid && s->graphs[i].key == key) { slot = i; break; }
        if (slot < 0 && !s->graphs[i].valid) slot = i;
    }
    if (slot < 0) slot = 0;
    if (s->graphs[slot].exec)  cudaGraphExecDestroy(s->graphs[slot].exec);
    if (s->graphs[slot].graph) cudaGraphDestroy(s->graphs[slot].graph);
    s->graphs[slot].key = key;
    s->graphs[slot].valid = 1;
    s->graphs[slot].graph = g;
    s->graphs[slot].exec = exec;
    s->stats.graph_captures++;
    return HELIX_OK;
}

helix_status_t helix_cuda_graph_replay(helix_bk_ctx_t* ctx, uint64_t key, int* out_hit) {
    if (out_hit) *out_hit = 0;
    if (!ctx) return HELIX_ERR_INVALID;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s) return HELIX_ERR_INVALID;
    for (int i = 0; i < HELIX_CUDA_MAX_GRAPHS; i++) {
        if (s->graphs[i].valid && s->graphs[i].key == key) {
            if (cudaGraphLaunch(s->graphs[i].exec, s->stream) != cudaSuccess)
                return HELIX_ERR_IO;
            s->stats.graph_replays++;
            if (out_hit) *out_hit = 1;
            return HELIX_OK;
        }
    }
    return HELIX_OK;
}

void helix_cuda_graph_invalidate(helix_bk_ctx_t* ctx, uint64_t key) {
    if (!ctx) return;
    cuda_state_t* s = ((struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s) return;
    for (int i = 0; i < HELIX_CUDA_MAX_GRAPHS; i++) {
        if (s->graphs[i].valid && s->graphs[i].key == key) {
            if (s->graphs[i].exec)  cudaGraphExecDestroy(s->graphs[i].exec);
            if (s->graphs[i].graph) cudaGraphDestroy(s->graphs[i].graph);
            memset(&s->graphs[i], 0, sizeof(s->graphs[i]));
            s->stats.graph_invalidations++;
        }
    }
}

helix_status_t helix_cuda_get_stats(const helix_bk_ctx_t* ctx, helix_cuda_stats_t* out) {
    if (!ctx || !out) return HELIX_ERR_INVALID;
    const cuda_state_t* s = ((const struct helix_bk_ctx_cu*)ctx)->cu;
    if (!s) return HELIX_ERR_INVALID;
    *out = s->stats;
    return HELIX_OK;
}

#else /* !HELIX_HAVE_CUDA — strict honest stubs, NEVER fake GPU success */

helix_status_t helix_cuda_query_caps(int dev_idx, helix_cuda_caps_t* out) {
    (void)dev_idx;
    if (out) memset(out, 0, sizeof(*out));
    return HELIX_ERR_UNSUPPORTED;
}
helix_status_t helix_cuda_discover_topology(helix_cuda_topology_t* out) {
    if (out) memset(out, 0, sizeof(*out));
    return HELIX_ERR_UNSUPPORTED;
}
helix_status_t helix_cuda_ctx_open(helix_bk_ctx_t** out, char* err, size_t err_cap) {
    if (out) *out = NULL;
    if (err && err_cap)
        snprintf(err, err_cap, "CUDA backend not compiled (enable -DHELIX_ENABLE_CUDA=ON on a CUDA host)");
    return HELIX_ERR_UNSUPPORTED;
}
void helix_cuda_ctx_close(helix_bk_ctx_t* ctx) { (void)ctx; }
const char* helix_cuda_ctx_device_name(const helix_bk_ctx_t* ctx) { (void)ctx; return "unavailable"; }
helix_status_t helix_cuda_buf_alloc(helix_bk_ctx_t* ctx, size_t bytes, helix_bk_buf_t** out) {
    (void)ctx; (void)bytes; if (out) *out = NULL; return HELIX_ERR_UNSUPPORTED;
}
void helix_cuda_buf_free(helix_bk_ctx_t* ctx, helix_bk_buf_t* buf) { (void)ctx; (void)buf; }
helix_status_t helix_cuda_buf_upload(helix_bk_ctx_t* ctx, helix_bk_buf_t* dst, const void* src, size_t bytes) {
    (void)ctx; (void)dst; (void)src; (void)bytes; return HELIX_ERR_UNSUPPORTED;
}
helix_status_t helix_cuda_buf_download(helix_bk_ctx_t* ctx, const helix_bk_buf_t* src, void* dst, size_t bytes) {
    (void)ctx; (void)src; (void)dst; (void)bytes; return HELIX_ERR_UNSUPPORTED;
}
helix_status_t helix_cuda_ctx_sync(helix_bk_ctx_t* ctx) { (void)ctx; return HELIX_ERR_UNSUPPORTED; }
helix_status_t helix_cuda_gemm_f32(helix_bk_ctx_t* ctx, const float* A, const float* B, float* C,
                                   uint32_t M, uint32_t N, uint32_t K) {
    (void)ctx; (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; return HELIX_ERR_UNSUPPORTED;
}
helix_status_t helix_cuda_silu_mul_f32(helix_bk_ctx_t* ctx, float* gate, const float* up, uint32_t n) {
    (void)ctx; (void)gate; (void)up; (void)n; return HELIX_ERR_UNSUPPORTED;
}
helix_status_t helix_cuda_alloc_pinned(helix_bk_ctx_t* ctx, size_t bytes, void** out_ptr) {
    (void)ctx; (void)bytes; if (out_ptr) *out_ptr = NULL; return HELIX_ERR_UNSUPPORTED;
}
void helix_cuda_free_pinned(helix_bk_ctx_t* ctx, void* ptr, size_t bytes) { (void)ctx; (void)ptr; (void)bytes; }
helix_status_t helix_cuda_graph_begin(helix_bk_ctx_t* ctx, uint64_t key) { (void)ctx; (void)key; return HELIX_ERR_UNSUPPORTED; }
helix_status_t helix_cuda_graph_end(helix_bk_ctx_t* ctx, uint64_t key) { (void)ctx; (void)key; return HELIX_ERR_UNSUPPORTED; }
helix_status_t helix_cuda_graph_replay(helix_bk_ctx_t* ctx, uint64_t key, int* out_hit) {
    (void)ctx; (void)key; if (out_hit) *out_hit = 0; return HELIX_ERR_UNSUPPORTED;
}
void helix_cuda_graph_invalidate(helix_bk_ctx_t* ctx, uint64_t key) { (void)ctx; (void)key; }
helix_status_t helix_cuda_get_stats(const helix_bk_ctx_t* ctx, helix_cuda_stats_t* out) {
    (void)ctx; if (out) memset(out, 0, sizeof(*out)); return HELIX_ERR_UNSUPPORTED;
}

#endif /* HELIX_HAVE_CUDA */

int helix_cuda_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = HELIX_BK_CUDA;
    out->name = "cuda";
    out->dev_type = HELIX_DEV_DGPU;
    out->priority = 300;
#ifdef HELIX_HAVE_CUDA
    helix_cuda_caps_t c;
    if (helix_cuda_query_caps(0, &c) == HELIX_OK) {
        out->available = 1;
        out->mem_total_bytes = c.total_vram_bytes;
        out->mem_free_bytes = c.free_vram_bytes;
        out->mem_is_shared = 0;
        out->caps = HELIX_BK_CAP_F32_GEMM | HELIX_BK_CAP_F32_SILU |
                    HELIX_BK_CAP_Q4K_NATIVE | HELIX_BK_CAP_Q6K_NATIVE |
                    HELIX_BK_CAP_ATTENTION | HELIX_BK_CAP_KV_CACHE |
                    HELIX_BK_CAP_CONT_BATCH;
        snprintf(out->device_name, sizeof(out->device_name), "%.127s", c.name);
        snprintf(out->api_version, sizeof(out->api_version), "SM%d%d", c.major, c.minor);
        snprintf(out->driver_info, sizeof(out->driver_info),
                 "CUDA %s (%d SMs, %.0f GB/s, fp8=%d tma=%d nvfp4=%d)",
                 helix_cuda_arch_name(c.arch), c.sm_count, c.peak_bw_gbps,
                 c.has_fp8, c.has_tma, c.has_nvfp4);
        snprintf(out->reason, sizeof(out->reason), "Native CUDA 6.0 backend available");
        return 1;
    }
    snprintf(out->device_name, sizeof(out->device_name), "CUDA built (no GPU detected)");
    snprintf(out->reason, sizeof(out->reason), "cudaGetDeviceCount returned 0");
    return 0;
#else
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "not built / no NVIDIA GPU");
    snprintf(out->reason, sizeof(out->reason), "Enable with -DHELIX_ENABLE_CUDA=ON on a CUDA host");
    return 0;
#endif
}