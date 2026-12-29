#include "../backend.h"
#include <stdio.h>
#include <string.h>

/* Optional Apple Metal backend probe.
 * Only available on macOS / Apple Silicon with Metal framework enabled.
 * Never fakes device availability or kernel execution. */
int helix_metal_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = HELIX_BK_INTEL; /* placeholder slot kept distinct from CPU/CUDA/ROCm/VK */
    out->name = "metal";
    out->dev_type = HELIX_DEV_IGPU;
    out->priority = 270;
#if defined(__APPLE__) && defined(HELIX_ENABLE_METAL) && HELIX_ENABLE_METAL
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "Apple Metal (Objective-C backend not yet compiled)");
    snprintf(out->reason, sizeof(out->reason), "Requires macOS Apple Silicon host + Metal SDK validation");
#else
    out->available = 0;
    snprintf(out->device_name, sizeof(out->device_name), "not built / non-Apple host");
    snprintf(out->reason, sizeof(out->reason), "Apple Metal backend is macOS/Apple-Silicon only");
#endif
    return 0;
}