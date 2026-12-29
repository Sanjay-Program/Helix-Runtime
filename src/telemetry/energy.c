#define _POSIX_C_SOURCE 200809L
#include "energy.h"

#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

const char* helix_energy_src_name(helix_energy_src_t src) {
    switch (src) {
        case HELIX_ENERGY_SRC_RAPL:  return "intel_rapl";
        case HELIX_ENERGY_SRC_NVML:  return "nvidia_nvml";
        case HELIX_ENERGY_SRC_HWMON: return "drm_hwmon";
        default:                     return "none";
    }
}

static int read_u64_file(const char* path, uint64_t* out, int* out_errno) {
    FILE* f = fopen(path, "r");
    if (!f) {
        if (out_errno) *out_errno = errno;
        return 0;
    }
    unsigned long long v = 0;
    int ok = (fscanf(f, "%llu", &v) == 1);
    if (!ok && out_errno) *out_errno = EIO;
    fclose(f);
    if (ok && out) *out = (uint64_t)v;
    return ok;
}

static int probe_rapl(uint64_t* out_uj, char* status, size_t cap) {
    int err = 0;
    uint64_t uj = 0;
    if (read_u64_file("/sys/class/powercap/intel-rapl:0/energy_uj", &uj, &err)) {
        if (out_uj) *out_uj = uj;
        if (status && cap) snprintf(status, cap, "available");
        return 1;
    }
    if (status && cap) {
        if (err == EACCES || err == EPERM) snprintf(status, cap, "permission_denied");
        else if (err == ENOENT) snprintf(status, cap, "not_present");
        else snprintf(status, cap, "error_%d", err);
    }
    return 0;
}

/* Optional runtime NVML query via dlopen (no link-time dependency on CUDA). */
typedef int (*pfn_nvml_init)(void);
typedef int (*pfn_nvml_shutdown)(void);
typedef int (*pfn_nvml_get_handle)(unsigned int, void**);
typedef int (*pfn_nvml_get_energy)(void*, unsigned long long*);
typedef int (*pfn_nvml_get_power)(void*, unsigned int*);

static int sample_nvml(uint64_t* out_uj, double* out_w, char* status, size_t cap) {
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        if (status && cap) snprintf(status, cap, "libnvidia-ml_not_found");
        return 0;
    }
    pfn_nvml_init fn_init = (pfn_nvml_init)dlsym(lib, "nvmlInit_v2");
    pfn_nvml_shutdown fn_shut = (pfn_nvml_shutdown)dlsym(lib, "nvmlShutdown");
    pfn_nvml_get_handle fn_handle = (pfn_nvml_get_handle)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
    pfn_nvml_get_energy fn_energy = (pfn_nvml_get_energy)dlsym(lib, "nvmlDeviceGetTotalEnergyConsumption");
    pfn_nvml_get_power fn_power = (pfn_nvml_get_power)dlsym(lib, "nvmlDeviceGetPowerUsage");
    if (!fn_init || !fn_shut || !fn_handle) {
        dlclose(lib);
        if (status && cap) snprintf(status, cap, "nvml_symbols_missing");
        return 0;
    }
    if (fn_init() != 0) {
        dlclose(lib);
        if (status && cap) snprintf(status, cap, "no_nvidia_driver");
        return 0;
    }
    void* dev = NULL;
    int ok = 0;
    if (fn_handle(0, &dev) == 0 && dev) {
        unsigned long long mj = 0;
        unsigned int mw = 0;
        if (fn_energy && fn_energy(dev, &mj) == 0) {
            if (out_uj) *out_uj = (uint64_t)mj * 1000ULL;
            ok = 1;
        }
        if (fn_power && fn_power(dev, &mw) == 0) {
            if (out_w) *out_w = (double)mw * 1e-3;
            ok = 1;
        }
    }
    fn_shut();
    dlclose(lib);
    if (status && cap) snprintf(status, cap, ok ? "available" : "query_unsupported");
    return ok;
}

static int probe_hwmon(double* out_w, char* status, size_t cap) {
    /* Standard AMD/Intel DRM hwmon path pattern check (card0/hwmon0..4). */
    char path[128];
    for (int c = 0; c < 4; c++) {
        for (int h = 0; h < 6; h++) {
            snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/hwmon/hwmon%d/power1_average", c, h);
            uint64_t uw = 0;
            if (read_u64_file(path, &uw, NULL)) {
                if (out_w) *out_w = (double)uw * 1e-6;
                if (status && cap) snprintf(status, cap, "available");
                return 1;
            }
        }
    }
    if (status && cap) snprintf(status, cap, "not_present");
    return 0;
}

void helix_energy_probe(helix_energy_caps_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->rapl_available  = probe_rapl(NULL, out->rapl_status, sizeof(out->rapl_status));
    out->nvml_available  = sample_nvml(NULL, NULL, out->nvml_status, sizeof(out->nvml_status));
    out->hwmon_available = probe_hwmon(NULL, out->hwmon_status, sizeof(out->hwmon_status));
}

helix_status_t helix_energy_sample(helix_energy_sample_t* out) {
    if (!out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    out->ts_ms = now_ms();
    out->gpu_util_pct = -1;
    out->gpu_temp_c = -1;

    uint64_t uj = 0;
    double pw = 0.0;
    if (sample_nvml(&uj, &pw, NULL, 0)) {
        out->source = HELIX_ENERGY_SRC_NVML;
        out->energy_uj = uj;
        out->power_watts = pw;
        out->valid = 1;
        return HELIX_OK;
    }
    if (probe_rapl(&uj, NULL, 0)) {
        out->source = HELIX_ENERGY_SRC_RAPL;
        out->energy_uj = uj;
        out->valid = 1;
        return HELIX_OK;
    }
    if (probe_hwmon(&pw, NULL, 0)) {
        out->source = HELIX_ENERGY_SRC_HWMON;
        out->power_watts = pw;
        out->valid = 1;
        return HELIX_OK;
    }
    return HELIX_ERR_UNSUPPORTED;
}

helix_status_t helix_energy_diff(const helix_energy_sample_t* start,
                                 const helix_energy_sample_t* stop,
                                 uint64_t tokens_generated,
                                 double usd_per_kwh,
                                 helix_energy_report_t* out) {
    if (!out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    out->tokens = tokens_generated;
    if (!start || !stop || !start->valid || !stop->valid || start->source != stop->source) {
        snprintf(out->note, sizeof(out->note),
                 "NOT MEASURED: no accessible hardware power counter (never substituted with TDP)");
        return HELIX_ERR_UNSUPPORTED;
    }
    double dt_s = (stop->ts_ms - start->ts_ms) * 1e-3;
    if (dt_s <= 0.0) {
        snprintf(out->note, sizeof(out->note), "invalid sample duration");
        return HELIX_ERR_INVALID;
    }
    out->source = stop->source;
    out->duration_s = dt_s;
    out->measured = 1;

    if (stop->energy_uj >= start->energy_uj && (stop->energy_uj > 0 || start->energy_uj > 0)) {
        out->energy_joules = (double)(stop->energy_uj - start->energy_uj) * 1e-6;
        out->avg_power_watts = out->energy_joules / dt_s;
    } else if (stop->power_watts > 0.0) {
        out->avg_power_watts = 0.5 * (start->power_watts + stop->power_watts);
        out->energy_joules = out->avg_power_watts * dt_s;
    } else {
        out->measured = 0;
        snprintf(out->note, sizeof(out->note), "energy counter wrapped or unavailable");
        return HELIX_ERR_IO;
    }

    if (out->energy_joules > 0.0 && tokens_generated > 0) {
        out->tokens_per_joule = (double)tokens_generated / out->energy_joules;
        if (usd_per_kwh > 0.0) {
            double j_per_m = (out->energy_joules / (double)tokens_generated) * 1e6;
            double kwh_per_m = j_per_m / 3.6e6;
            out->usd_per_m_tokens = kwh_per_m * usd_per_kwh;
        }
    }
    if (out->avg_power_watts > 0.0 && tokens_generated > 0) {
        double tps = (double)tokens_generated / dt_s;
        out->tokens_per_watt = tps / out->avg_power_watts;
    }
    snprintf(out->note, sizeof(out->note), "measured via %s", helix_energy_src_name(out->source));
    return HELIX_OK;
}