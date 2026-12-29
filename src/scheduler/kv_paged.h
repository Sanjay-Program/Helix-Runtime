#ifndef HELIX_KV_PAGED_H
#define HELIX_KV_PAGED_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_kv_pool helix_kv_pool_t;

typedef struct {
    size_t n_blocks;          /* total fixed-size pages in pool */
    size_t block_tokens;      /* tokens per page (e.g. 16) */
    size_t bytes_per_token;   /* K+V bytes per token across all layers */
} helix_kv_pool_cfg_t;

typedef struct {
    size_t total_blocks;
    size_t used_blocks;
    size_t peak_used_blocks;
    size_t total_bytes;
    size_t used_bytes;
    uint64_t alloc_count;
    uint64_t free_count;
    uint64_t denied_count;
} helix_kv_pool_stats_t;

helix_status_t helix_kv_pool_create(const helix_kv_pool_cfg_t* cfg, helix_kv_pool_t** out);
void helix_kv_pool_destroy(helix_kv_pool_t* pool);
void helix_kv_pool_stats(const helix_kv_pool_t* pool, helix_kv_pool_stats_t* out);

/* Allocates one page strictly owned by (tenant_id, req_id). */
helix_status_t helix_kv_alloc_block(helix_kv_pool_t* pool, uint64_t tenant_id,
                                    uint64_t req_id, uint32_t* out_block_id);
/* Frees and zeroes a page ONLY if owner matches (prevents cross-tenant free/reuse bugs). */
helix_status_t helix_kv_free_block(helix_kv_pool_t* pool, uint64_t tenant_id,
                                   uint64_t req_id, uint32_t block_id);
/* Frees and zeroes all pages owned by (tenant_id, req_id). */
size_t helix_kv_free_request(helix_kv_pool_t* pool, uint64_t tenant_id, uint64_t req_id);
/* Returns writable pointer ONLY if caller matches block owner. */
uint8_t* helix_kv_block_ptr(helix_kv_pool_t* pool, uint64_t tenant_id,
                            uint64_t req_id, uint32_t block_id, size_t* out_bytes);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_KV_PAGED_H */
