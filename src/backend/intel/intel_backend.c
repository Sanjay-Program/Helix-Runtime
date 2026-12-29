#include "../backend.h"
#include <stdio.h>
#include <string.h>

/* Intel GPU backend policy:
 * Uses Mesa ANV Vulkan (i915 / Intel UHD GT2) instead of adding an overlapping
 * Level Zero / oneAPI stack (neither libze_loader nor icx is installed locally). */
int helix_intel_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->id = HELIX_BK_INTEL;
    out->name = "intel";
    helix_bk_info_t vk;
    if (helix_vk_bk_probe(&vk) && vk.vendor_id == 0x8086u) {
        *out = vk;
        out->id = HELIX_BK_INTEL;
        out->name = "intel";
        out->priority = 120;
        snprintf(out->reason, sizeof(out->reason),
                 "Intel GPU supported via Mesa ANV Vulkan (no redundant Level Zero stack)");
        return 1;
    }
    out->available = 0;
    out->dev_type = HELIX_DEV_IGPU;
    snprintf(out->device_name, sizeof(out->device_name), "no Intel GPU via Vulkan/Level Zero");
    snprintf(out->reason, sizeof(out->reason), "Use --backend vulkan on Intel GPUs with Mesa ANV");
    return 0;
}
