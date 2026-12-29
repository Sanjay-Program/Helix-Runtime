#include "../backend.h"
#include <stdio.h>
#include <string.h>

/* Optional AMD ROCm / HIP backend probe.
 * Build with -DHELIX_ENABLE_ROCM=ON on a host with ROCm + AMD GPU.
 * Never fakes device availability or kernel execution. */
int helix_rocm_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = HELIX_BK_ROCM;
    out->name = "rocm";
    out->dev_type = HELIX_DEV_DGPU;
    out->priority = 280;
#if defined(HELIX_ENABLE_ROCM) && HELIX_ENABLE_ROCM
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "ROCm compiled (no AMD GPU detected)");
    snprintf(out->reason, sizeof(out->reason), "No AMD GPU / rocminfo runtime verified on this host");
#else
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "not built / no AMD GPU");
    snprintf(out->reason, sizeof(out->reason), "Not enabled (build with -DHELIX_ENABLE_ROCM=ON on ROCm hosts)");
#endif
    return 0;
}
