#include "cuda_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HELIX_HAVE_CUDA
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

helix_cuda_arch_t helix_cuda_classify_sm(int major, int minor) {
    (void)minor;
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

helix_status_t helix_cuda_query_caps(int dev_idx, helix_cuda_caps_t* out) {
    if (!out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
#ifdef HELIX_HAVE_CUDA
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || dev_idx < 0 || dev_idx >= count) {
        return HELIX_ERR_UNSUPPORTED;
    }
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
    out->l2_cache_bytes = (size_t)prop.l2CacheSize;
    out->total_vram_bytes = (uint64_t)(total_b ? total_b : prop.totalGlobalMem);
    out->free_vram_bytes = (uint64_t)free_b;
    out->has_tf32 = (prop.major >= 8);
    out->has_bf16 = (prop.major >= 8);
    out->has_fp8  = (prop.major > 8) || (prop.major == 8 && prop.minor >= 9);
    out->has_tma  = (prop.major >= 9);
    out->has_nvfp4 = (prop.major >= 10);
    out->has_graphs = (prop.major >= 7);
    snprintf(out->name, sizeof(out->name), "%.127s", prop.name);
    return HELIX_OK;
#else
    (void)dev_idx;
    return HELIX_ERR_UNSUPPORTED;
#endif
}

/* Native CUDA backend probe.
 * Never fabricates device availability or falls back to CPU silently. */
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
                    HELIX_BK_CAP_ATTENTION | HELIX_BK_CAP_KV_CACHE;
        snprintf(out->device_name, sizeof(out->device_name), "%.127s", c.name);
        snprintf(out->api_version, sizeof(out->api_version), "SM%d%d", c.major, c.minor);
        snprintf(out->driver_info, sizeof(out->driver_info), "CUDA %s (%d SMs, fp8=%d tma=%d nvfp4=%d)",
                 helix_cuda_arch_name(c.arch), c.sm_count, c.has_fp8, c.has_tma, c.has_nvfp4);
        snprintf(out->reason, sizeof(out->reason), "Native CUDA backend available");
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
