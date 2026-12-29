#ifndef HELIX_SERVER_H
#define HELIX_SERVER_H

#include "runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Public server configuration contract (independent of HTTP transport). */
typedef struct {
    const char* bind_host;          /* default: "127.0.0.1" */
    int port;                       /* default: 8080 */
    const char* model_path;         /* required */
    const char* model_id;           /* public /v1/models ID */
    const char* api_keys_csv;       /* inference-only bearer tokens */
    const char* admin_keys_csv;     /* admin bearer tokens (admin + infer + metrics) */
    const char* metrics_keys_csv;   /* optional /metrics bearer tokens */
    const char* cors_origin;        /* optional explicit CORS origin (default: disabled) */
    const char* control_center_dir; /* optional static dashboard dir */
    int n_threads;                  /* default: 2 */
    int ctx_size;                   /* default: 2048 */
    int max_tokens_cap;             /* default: 512 */
    int max_queue;                  /* default: 16 */
    int rate_limit_rpm;             /* default: 60 per key (0 = unlimited) */
    size_t max_body_bytes;          /* default: 262144 (256 KiB) */
    helix_kv_type_t kv_type;        /* default: HELIX_KV_F16 */
    helix_attn_mode_t attn_mode;    /* default: HELIX_ATTN_ONLINE */
    int disable_repack;
    /* Helix 4.2 persistent daemon options */
    const char* helix_home;         /* default: ~/.helix or $HELIX_HOME */
    int keep_alive_sec;             /* default: 300 (0 = keep loaded until stopped) */
    uint64_t memory_limit_mb;       /* default: 0 (no cap) */
    int daemon_mode;                /* 1 = use registry + PID/lock + management API */
} helix_server_cfg_t;

#ifdef __cplusplus
}
#endif

#endif /* HELIX_SERVER_H */
