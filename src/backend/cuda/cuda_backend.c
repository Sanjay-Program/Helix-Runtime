#include "../backend.h"
#include <stdio.h>
#include <string.h>

/* Optional NVIDIA CUDA backend probe.
 * Build with -DHELIX_ENABLE_CUDA=ON on a host with CUDA Toolkit + NVIDIA GPU.
 * Never fakes device availability or kernel execution. */
int helix_cuda_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = HELIX_BK_CUDA;
    out->name = "cuda";
    out->dev_type = HELIX_DEV_DGPU;
    out->priority = 300;
#if defined(HELIX_ENABLE_CUDA) && HELIX_ENABLE_CUDA
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "CUDA compiled (no GPU verified)");
    snprintf(out->reason, sizeof(out->reason), "CUDA runtime probe not tested on NVIDIA hardware");
#else
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "not built / no NVIDIA GPU");
    snprintf(out->reason, sizeof(out->reason), "Not enabled (build with -DHELIX_ENABLE_CUDA=ON on CUDA hosts)");
#endif
    return 0;
}
