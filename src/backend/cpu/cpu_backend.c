#define _POSIX_C_SOURCE 200809L
#include "../backend.h"
#include "bdna.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t read_mem_total(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemTotal: %llu kB", (unsigned long long*)&kb) == 1) break;
    }
    fclose(f);
    return kb * 1024ULL;
}

static uint64_t read_mem_avail(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %llu kB", (unsigned long long*)&kb) == 1) break;
    }
    fclose(f);
    return kb * 1024ULL;
}

static void read_cpu_model(char out[128]) {
    snprintf(out, 128, "Generic CPU");
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "model name", 10) == 0) {
            const char* c = strchr(line, ':');
            if (c) {
                c++;
                while (*c == ' ' || *c == '\t') c++;
                snprintf(out, 128, "%s", c);
                size_t l = strlen(out);
                while (l > 0 && (out[l - 1] == '\n' || out[l - 1] == '\r')) out[--l] = '\0';
            }
            break;
        }
    }
    fclose(f);
}

int helix_cpu_bk_probe(helix_bk_info_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    helix_cpu_caps_t caps;
    helix_cpu_detect(&caps);
    out->id = HELIX_BK_CPU;
    out->name = "cpu";
    out->available = 1;
    out->priority = 100;
    out->dev_type = HELIX_DEV_CPU;
    read_cpu_model(out->device_name);
    snprintf(out->driver_info, sizeof(out->driver_info), "%s (%d threads, %s)",
             helix_backend_name(caps.recommended_backend), caps.n_cpus, caps.arch);
    snprintf(out->api_version, sizeof(out->api_version), "C17");
    out->mem_total_bytes = read_mem_total();
    out->mem_free_bytes = read_mem_avail();
    out->mem_is_shared = 0;
    out->caps = HELIX_BK_CAP_F32_GEMM | HELIX_BK_CAP_F32_SILU |
                HELIX_BK_CAP_Q4K_NATIVE | HELIX_BK_CAP_Q6K_NATIVE |
                HELIX_BK_CAP_KV_CACHE | HELIX_BK_CAP_ATTENTION |
                HELIX_BK_CAP_CONT_BATCH;
    snprintf(out->reason, sizeof(out->reason),
             "Always available; native %s quantized p16 kernels + continuous batching",
             helix_backend_name(caps.recommended_backend));
    return 1;
}
