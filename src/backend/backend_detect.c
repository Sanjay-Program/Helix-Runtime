#include "backend.h"
#include <string.h>

size_t helix_bk_discover(helix_bk_info_t* out, size_t cap) {
    if (!out || cap == 0) return 0;
    size_t n = 0;
    if (n < cap) { helix_cpu_bk_probe(&out[n]); n++; }
    if (n < cap) { helix_vk_bk_probe(&out[n]); n++; }
    if (n < cap) { helix_intel_bk_probe(&out[n]); n++; }
    if (n < cap) { helix_cuda_bk_probe(&out[n]); n++; }
    if (n < cap) { helix_rocm_bk_probe(&out[n]); n++; }
    return n;
}

helix_status_t helix_bk_get_info(helix_bk_id_t id, helix_bk_info_t* out) {
    if (!out) return HELIX_ERR_INVALID;
    switch (id) {
        case HELIX_BK_CPU:    helix_cpu_bk_probe(out); return HELIX_OK;
        case HELIX_BK_VULKAN: helix_vk_bk_probe(out); return HELIX_OK;
        case HELIX_BK_INTEL:  helix_intel_bk_probe(out); return HELIX_OK;
        case HELIX_BK_CUDA:   helix_cuda_bk_probe(out); return HELIX_OK;
        case HELIX_BK_ROCM:   helix_rocm_bk_probe(out); return HELIX_OK;
        default:              return HELIX_ERR_INVALID;
    }
}
