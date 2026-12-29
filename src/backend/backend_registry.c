#define _POSIX_C_SOURCE 200809L
#include "backend.h"
#include "cuda/cuda_backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct helix_bk_buf {
    void* ptr;
    size_t bytes;
    int is_vk;
    void* vk_buf;
    void* vk_mem;
};

struct helix_bk_ctx {
    helix_bk_id_t id;
    char dev_name[128];
    void* vk_state;
};

const char* helix_bk_name(helix_bk_id_t id) {
    switch (id) {
        case HELIX_BK_AUTO:   return "auto";
        case HELIX_BK_CPU:    return "cpu";
        case HELIX_BK_VULKAN: return "vulkan";
        case HELIX_BK_CUDA:   return "cuda";
        case HELIX_BK_ROCM:   return "rocm";
        case HELIX_BK_INTEL:  return "intel";
        default:              return "unknown";
    }
}

helix_bk_id_t helix_bk_parse(const char* name) {
    if (!name || !name[0] || strcmp(name, "auto") == 0) return HELIX_BK_AUTO;
    if (strcmp(name, "cpu") == 0)    return HELIX_BK_CPU;
    if (strcmp(name, "vulkan") == 0) return HELIX_BK_VULKAN;
    if (strcmp(name, "cuda") == 0)   return HELIX_BK_CUDA;
    if (strcmp(name, "rocm") == 0)   return HELIX_BK_ROCM;
    if (strcmp(name, "intel") == 0)  return HELIX_BK_INTEL;
    return (helix_bk_id_t)-1;
}

helix_bk_id_t helix_bk_select_auto(int low_memory, char* out_reason, size_t reason_cap) {
    helix_bk_info_t devs[8];
    size_t n = helix_bk_discover(devs, 8);
    int has_dgpu_cuda = 0, has_dgpu_vk = 0, has_igpu_vk = 0;
    const char* vk_name = "";
    for (size_t i = 0; i < n; i++) {
        if (!devs[i].available) continue;
        if (devs[i].id == HELIX_BK_CUDA && devs[i].dev_type == HELIX_DEV_DGPU) has_dgpu_cuda = 1;
        if (devs[i].id == HELIX_BK_VULKAN) {
            vk_name = devs[i].device_name;
            if (devs[i].dev_type == HELIX_DEV_DGPU) has_dgpu_vk = 1;
            else if (devs[i].dev_type == HELIX_DEV_IGPU) has_igpu_vk = 1;
        }
    }
    if (has_dgpu_cuda && !low_memory) {
        if (out_reason && reason_cap) snprintf(out_reason, reason_cap, "Dedicated NVIDIA CUDA GPU available");
        return HELIX_BK_CUDA;
    }
    if (has_dgpu_vk && !low_memory) {
        if (out_reason && reason_cap) snprintf(out_reason, reason_cap, "Dedicated Vulkan GPU available: %s", vk_name);
        return HELIX_BK_VULKAN;
    }
    if (has_igpu_vk) {
        if (out_reason && reason_cap)
            snprintf(out_reason, reason_cap,
                     "CPU selected over integrated GPU (%s): native AVX-512 VNNI/AVX2 quantized p16 kernels + continuous batching outperform shared-RAM F32 shaders; pass --backend vulkan for GPU compute",
                     vk_name);
        return HELIX_BK_CPU;
    }
    if (out_reason && reason_cap)
        snprintf(out_reason, reason_cap, "CPU selected: only verified backend on this system");
    return HELIX_BK_CPU;
}

helix_status_t helix_bk_open(helix_bk_id_t id, helix_bk_ctx_t** out, char* err, size_t err_cap) {
    if (!out) return HELIX_ERR_INVALID;
    *out = NULL;
    if (id == HELIX_BK_AUTO) {
        id = helix_bk_select_auto(0, NULL, 0);
    }
    if (id == HELIX_BK_INTEL) id = HELIX_BK_VULKAN;

    if (id == HELIX_BK_CPU) {
        helix_bk_info_t info;
        helix_cpu_bk_probe(&info);
        helix_bk_ctx_t* c = (helix_bk_ctx_t*)calloc(1, sizeof(*c));
        if (!c) return HELIX_ERR_NOMEM;
        c->id = HELIX_BK_CPU;
        snprintf(c->dev_name, sizeof(c->dev_name), "%s", info.device_name);
        *out = c;
        return HELIX_OK;
    }
    if (id == HELIX_BK_VULKAN) {
        return helix_vk_ctx_open(out, err, err_cap);
    }
    if (id == HELIX_BK_CUDA) {
        return helix_cuda_ctx_open(out, err, err_cap);
    }
    if (err && err_cap) {
        helix_bk_info_t info;
        if (helix_bk_get_info(id, &info) == HELIX_OK)
            snprintf(err, err_cap, "backend '%s' unavailable: %s", helix_bk_name(id), info.reason);
        else
            snprintf(err, err_cap, "unknown backend");
    }
    return HELIX_ERR_UNSUPPORTED;
}

void helix_bk_close(helix_bk_ctx_t* ctx) {
    if (!ctx) return;
    if (ctx->id == HELIX_BK_VULKAN) { helix_vk_ctx_close(ctx); return; }
    if (ctx->id == HELIX_BK_CUDA)   { helix_cuda_ctx_close(ctx); return; }
    free(ctx);
}

helix_bk_id_t helix_bk_ctx_id(const helix_bk_ctx_t* ctx) { return ctx ? ctx->id : HELIX_BK_CPU; }

const char* helix_bk_ctx_device_name(const helix_bk_ctx_t* ctx) {
    if (!ctx) return "none";
    if (ctx->id == HELIX_BK_VULKAN) return helix_vk_ctx_device_name(ctx);
    if (ctx->id == HELIX_BK_CUDA)   return helix_cuda_ctx_device_name(ctx);
    return ctx->dev_name;
}

helix_status_t helix_bk_alloc(helix_bk_ctx_t* ctx, size_t bytes, helix_bk_buf_t** out) {
    if (!ctx || !out || bytes == 0) return HELIX_ERR_INVALID;
    *out = NULL;
    if (ctx->id == HELIX_BK_VULKAN) return helix_vk_buf_alloc(ctx, bytes, out);
    if (ctx->id == HELIX_BK_CUDA)   return helix_cuda_buf_alloc(ctx, bytes, out);
    helix_bk_buf_t* b = (helix_bk_buf_t*)calloc(1, sizeof(*b));
    if (!b) return HELIX_ERR_NOMEM;
    b->ptr = calloc(1, bytes);
    if (!b->ptr) { free(b); return HELIX_ERR_NOMEM; }
    b->bytes = bytes;
    *out = b;
    return HELIX_OK;
}

void helix_bk_free(helix_bk_ctx_t* ctx, helix_bk_buf_t* buf) {
    if (!buf) return;
    if (ctx && ctx->id == HELIX_BK_VULKAN) { helix_vk_buf_free(ctx, buf); return; }
    if (ctx && ctx->id == HELIX_BK_CUDA)   { helix_cuda_buf_free(ctx, buf); return; }
    if (buf->ptr) { memset(buf->ptr, 0, buf->bytes); free(buf->ptr); }
    free(buf);
}

helix_status_t helix_bk_upload(helix_bk_ctx_t* ctx, helix_bk_buf_t* dst, const void* src, size_t bytes) {
    if (!ctx || !dst || !src || bytes > dst->bytes) return HELIX_ERR_INVALID;
    if (ctx->id == HELIX_BK_VULKAN) return helix_vk_buf_upload(ctx, dst, src, bytes);
    if (ctx->id == HELIX_BK_CUDA)   return helix_cuda_buf_upload(ctx, dst, src, bytes);
    memcpy(dst->ptr, src, bytes);
    return HELIX_OK;
}

helix_status_t helix_bk_download(helix_bk_ctx_t* ctx, const helix_bk_buf_t* src, void* dst, size_t bytes) {
    if (!ctx || !src || !dst || bytes > src->bytes) return HELIX_ERR_INVALID;
    if (ctx->id == HELIX_BK_VULKAN) return helix_vk_buf_download(ctx, src, dst, bytes);
    if (ctx->id == HELIX_BK_CUDA)   return helix_cuda_buf_download(ctx, src, dst, bytes);
    memcpy(dst, src->ptr, bytes);
    return HELIX_OK;
}

helix_status_t helix_bk_sync(helix_bk_ctx_t* ctx) {
    if (ctx && ctx->id == HELIX_BK_CUDA) return helix_cuda_ctx_sync(ctx);
    return HELIX_OK; /* Vulkan kernels wait on fence synchronously per submit. */
}

helix_status_t helix_bk_gemm_f32(helix_bk_ctx_t* ctx,
                                 const float* A, const float* B, float* C,
                                 uint32_t M, uint32_t N, uint32_t K) {
    if (!ctx || !A || !B || !C || M == 0 || N == 0 || K == 0) return HELIX_ERR_INVALID;
    if (ctx->id == HELIX_BK_VULKAN) return helix_vk_gemm_f32(ctx, A, B, C, M, N, K);
    if (ctx->id == HELIX_BK_CUDA)   return helix_cuda_gemm_f32(ctx, A, B, C, M, N, K);
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            float acc = 0.0f;
            const float* arow = A + (size_t)i * K;
            for (uint32_t k = 0; k < K; k++) acc += arow[k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = acc;
        }
    }
    return HELIX_OK;
}

helix_status_t helix_bk_silu_mul_f32(helix_bk_ctx_t* ctx,
                                     float* gate, const float* up, uint32_t n) {
    if (!ctx || !gate || !up || n == 0) return HELIX_ERR_INVALID;
    if (ctx->id == HELIX_BK_VULKAN) return helix_vk_silu_mul_f32(ctx, gate, up, n);
    if (ctx->id == HELIX_BK_CUDA)   return helix_cuda_silu_mul_f32(ctx, gate, up, n);
    for (uint32_t i = 0; i < n; i++) {
        float x = gate[i];
        gate[i] = (x / (1.0f + expf(-x))) * up[i];
    }
    return HELIX_OK;
}
