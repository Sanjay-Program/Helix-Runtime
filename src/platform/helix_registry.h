#ifndef HELIX_REGISTRY_H
#define HELIX_REGISTRY_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HELIX_MANIFEST_SCHEMA_VERSION 1
#define HELIX_CONFIG_SCHEMA_VERSION   1
#define HELIX_DEFAULT_PORT            11434

typedef struct {
    int schema_version;
    char host[64];
    int port;
    char default_model[128];
    int ctx_size;
    int threads;
    char helix_home[512];
    int keep_alive_sec;
    int memory_limit_mb;
    char log_level[16];
    char api_key[128];
    char cors_origin[256];
} helix_config_t;

typedef struct {
    int schema_version;
    char name[128];
    char digest[80];       /* "sha256:<64 hex>" */
    char blob_path[512];   /* internal absolute path — never expose publicly */
    uint64_t size_bytes;
    char arch[64];
    uint32_t context_length;
    uint32_t vocab_size;
    char quant_hint[32];
    char source[256];
    int64_t created_at;
} helix_manifest_t;

typedef struct {
    const char* name;
    const char* url;
    const char* sha256_hex;
    const char* quant;
    const char* notes;
    uint64_t approx_bytes;
} helix_catalog_entry_t;

/* Pure C17 SHA-256 (FIPS 180-4). Writes 64 lowercase hex chars + NUL. */
void helix_sha256_bytes(const void* data, size_t len, char out_hex[65]);
helix_status_t helix_sha256_file(const char* path, char out_hex[65], uint64_t* out_size);

/* Model alias & filename safety validation. */
int helix_model_name_valid(const char* name);
void helix_model_name_to_file(const char* name, char* out, size_t cap);

/* Resolve ~/.helix (or $HELIX_HOME) and ensure standard subdirs exist. */
helix_status_t helix_home_init(char out_home[512], char* err, size_t err_cap);
void helix_pid_path(const char* home, char out[512]);
void helix_lock_path(const char* home, char out[512]);
void helix_log_path(const char* home, char out[512]);

/* Configuration load/save/default (~/.helix/config/config.json). */
void helix_config_defaults(helix_config_t* cfg, const char* home);
helix_status_t helix_config_load(const char* home, helix_config_t* cfg);
helix_status_t helix_config_save(const char* home, const helix_config_t* cfg);
helix_status_t helix_config_set_kv(helix_config_t* cfg, const char* key, const char* val,
                                   char* err, size_t err_cap);

/* Verified model catalog (only models verified by Helix's GGUF loader). */
size_t helix_catalog_list(const helix_catalog_entry_t** out_list);
const helix_catalog_entry_t* helix_catalog_find(const char* name);

/* Validate GGUF file before registration (rejects bad magic/corrupt/unsupported). */
helix_status_t helix_validate_gguf(const char* path, char out_arch[64],
                                   uint32_t* out_ctx, uint32_t* out_vocab,
                                   char out_quant[32], char* err, size_t err_cap);

/* Registry CRUD (content-addressed dedup in blobs/, versioned manifests/). */
helix_status_t helix_registry_create(const char* home, const char* name,
                                     const char* src_path, const char* source_label,
                                     int move_src, helix_manifest_t* out,
                                     char* err, size_t err_cap);
helix_status_t helix_registry_pull(const char* home, const char* name,
                                   const char* override_url,
                                   const char* expected_sha256,
                                   helix_manifest_t* out,
                                   char* err, size_t err_cap);
helix_status_t helix_registry_get(const char* home, const char* name, helix_manifest_t* out);
helix_status_t helix_registry_list(const char* home, helix_manifest_t** out_arr, size_t* out_count);
helix_status_t helix_registry_rm(const char* home, const char* name, int force_check_done,
                                 char* err, size_t err_cap);
uint64_t helix_registry_total_bytes(const char* home);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_REGISTRY_H */
