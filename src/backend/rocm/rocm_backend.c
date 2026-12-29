#include "../backend.h"
#include <stdio.h>
#include <string.h>

#if defined(HELIX_ENABLE_ROCM) && HELIX_ENABLE_ROCM
#include <hip/hip_runtime.h>
#endif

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
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess && count > 0) {
        hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            out->available = 1;
            out->mem_total_bytes = (uint64_t)prop.totalGlobalMem;
            out->mem_is_shared = prop.integrated ? 1 : 0;
            out->dev_type = prop.integrated ? HELIX_DEV_IGPU : HELIX_DEV_DGPU;
            snprintf(out->device_name, sizeof(out->device_name), "%.127s", prop.name);
            snprintf(out->api_version, sizeof(out->api_version), "%s", prop.gcnArchName);
            snprintf(out->driver_info, sizeof(out->driver_info), "HIP (%d CUs)", prop.multiProcessorCount);
            snprintf(out->reason, sizeof(out->reason), "HIP device detected (kernel execution NOT yet integrated)");
            return 1;
        }
    }
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "ROCm compiled (no AMD GPU detected)");
    snprintf(out->reason, sizeof(out->reason), "hipGetDeviceCount returned 0");
#else
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "not built / no AMD GPU");
    snprintf(out->reason, sizeof(out->reason), "Not enabled (build with -DHELIX_ENABLE_ROCM=ON on ROCm hosts)");
#endif
    return 0;
}