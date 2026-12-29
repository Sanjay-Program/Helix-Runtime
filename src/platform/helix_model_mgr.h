#ifndef HELIX_MODEL_MGR_H
#define HELIX_MODEL_MGR_H

#include "helix/runtime.h"
#include "helix_registry.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_MSTATE_UNLOADED  = 0,
    HELIX_MSTATE_LOADING   = 1,
    HELIX_MSTATE_READY     = 2,
    HELIX_MSTATE_BUSY      = 3,
    HELIX_MSTATE_UNLOADING = 4,
    HELIX_MSTATE_ERROR     = 5
} helix_model_state_t;

typedef struct helix_model_mgr helix_model_mgr_t;

typedef struct {
    helix_model_state_t state;
    char model_name[128];
    char digest[80];
    char arch[64];
    char backend[32];
    int ctx_size;
    int vocab_size;
    int active_requests;
    uint64_t model_size_bytes;
    uint64_t rss_bytes;
    uint64_t load_ms;
    int64_t loaded_at;
    int64_t last_used_at;
    int64_t expires_at;
    int keep_alive_sec;
    int total_reuses;
    char error_msg[256];
} helix_mgr_snapshot_t;

typedef struct {
    char helix_home[512];
    int ctx_size;
    int n_threads;
    int keep_alive_sec;
    uint64_t memory_limit_mb;
    int disable_repack;
    helix_kv_type_t kv_type;
    helix_attn_mode_t attn_mode;
} helix_mgr_cfg_t;

const char* helix_mstate_name(helix_model_state_t st);

helix_status_t helix_mgr_create(const helix_mgr_cfg_t* cfg, helix_model_mgr_t** out,
                                char* err, size_t err_cap);
void helix_mgr_destroy(helix_model_mgr_t* mgr);

/* Ensure model_name is loaded (by registry name or explicit path) and acquire
 * an execution lease. Caller MUST call helix_mgr_release() when done.
 * Returns HELIX_OK with *out_model and *out_info valid while leased. */
helix_status_t helix_mgr_acquire(helix_model_mgr_t* mgr,
                                 const char* model_name,
                                 const char* direct_path,
                                 int override_keep_alive,
                                 helix_model_t** out_model,
                                 helix_model_info_t* out_info,
                                 int* out_reused,
                                 char* err, size_t err_cap);
void helix_mgr_release(helix_model_mgr_t* mgr);

/* Explicit load without holding an execution lease. */
helix_status_t helix_mgr_preload(helix_model_mgr_t* mgr,
                                 const char* model_name,
                                 const char* direct_path,
                                 char* err, size_t err_cap);

/* Explicit unload. Returns HELIX_ERR_BUSY if requests are active. */
helix_status_t helix_mgr_unload(helix_model_mgr_t* mgr, const char* expected_name);

/* Check if model_name is currently loaded or loading/busy (used by delete guard). */
int helix_mgr_is_in_use(helix_model_mgr_t* mgr, const char* model_name);

/* Thread-safe snapshot for /api/ps, /ready, /v1/admin/status. */
void helix_mgr_snapshot(helix_model_mgr_t* mgr, helix_mgr_snapshot_t* out);

/* Trigger idle keep-alive expiry check (also run automatically by reaper thread). */
void helix_mgr_reap_idle(helix_model_mgr_t* mgr);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MODEL_MGR_H */
