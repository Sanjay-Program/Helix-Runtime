#ifndef HELIX_ENERGY_H
#define HELIX_ENERGY_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_ENERGY_SRC_NONE   = 0,
    HELIX_ENERGY_SRC_RAPL   = 1,
    HELIX_ENERGY_SRC_NVML   = 2,
    HELIX_ENERGY_SRC_HWMON  = 3
} helix_energy_src_t;

typedef struct {
    int rapl_available;
    int nvml_available;
    int hwmon_available;
    char rapl_status[64];
    char nvml_status[64];
    char hwmon_status[64];
} helix_energy_caps_t;

typedef struct {
    helix_energy_src_t source;
    double ts_ms;
    int valid;
    uint64_t energy_uj;       /* cumulative counter if available */
    double power_watts;       /* instantaneous reading if available */
    int gpu_util_pct;         /* -1 if unavailable */
    int gpu_temp_c;           /* -1 if unavailable */
    uint64_t gpu_mem_used;    /* 0 if unavailable */
    uint64_t gpu_mem_total;   /* 0 if unavailable */
} helix_energy_sample_t;

typedef struct {
    helix_energy_src_t source;
    int measured;             /* 1 ONLY when backed by real hardware counters */
    double duration_s;
    double energy_joules;     /* 0 when measured==0 */
    double avg_power_watts;   /* 0 when measured==0 */
    uint64_t tokens;
    double tokens_per_joule;  /* 0 when measured==0 */
    double tokens_per_watt;   /* 0 when measured==0 */
    double usd_per_m_tokens;  /* 0 when measured==0 or usd_per_kwh<=0 */
    char note[128];
} helix_energy_report_t;

const char* helix_energy_src_name(helix_energy_src_t src);

/* Probes real OS/driver power telemetry (NEVER substitutes TDP estimates). */
void helix_energy_probe(helix_energy_caps_t* out);

/* Takes a real measurement sample from the best available hardware counter. */
helix_status_t helix_energy_sample(helix_energy_sample_t* out);

/* Computes energy/power/efficiency delta between two samples (no fabrication). */
helix_status_t helix_energy_diff(const helix_energy_sample_t* start,
                                 const helix_energy_sample_t* stop,
                                 uint64_t tokens_generated,
                                 double usd_per_kwh,
                                 helix_energy_report_t* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_ENERGY_H */