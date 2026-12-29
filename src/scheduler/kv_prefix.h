#ifndef HELIX_KV_PREFIX_H
#define HELIX_KV_PREFIX_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct helix_prefix_cache helix_prefix_cache_t;

typedef struct {
    size_t max_blocks;        /* capacity in fixed-size token blocks */
    size_t block_tokens;      /* tokens per block (e.g. 16) */
    size_t bytes_per_block;   /* payload bytes stored per block */
} helix_prefix_cfg_t;

typedef struct {
    size_t capacity_blocks;
    size_t used_blocks;
    size_t pinned_blocks;
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
    uint64_t evictions;
} helix_prefix_stats_t;

helix_status_t helix_prefix_create(const helix_prefix_cfg_t* cfg, helix_prefix_cache_t** out);
void helix_prefix_destroy(helix_prefix_cache_t* pc);
void helix_prefix_stats(const helix_prefix_cache_t* pc, helix_prefix_stats_t* out);

/* Compute chain hash for a block of token IDs scoped to `tenant_id`. */
uint64_t helix_prefix_hash(uint64_t tenant_id, uint64_t prev_hash,
                           const int* tokens, size_t n_tokens);

/* Look up and pin (refcount++) a cached prefix block scoped to `tenant_id`. */
int helix_prefix_lookup_pin(helix_prefix_cache_t* pc, uint64_t tenant_id,
                            uint64_t hash, const void** out_data, size_t* out_bytes);

/* Unpin a previously pinned block (allows LRU eviction when refcount == 0). */
void helix_prefix_unpin(helix_prefix_cache_t* pc, uint64_t tenant_id, uint64_t hash);

/* Insert a block (evicting oldest unpinned LRU entry if full; zero-on-evict). */
helix_status_t helix_prefix_insert(helix_prefix_cache_t* pc, uint64_t tenant_id,
                                   uint64_t hash, const void* data, size_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_KV_PREFIX_H */
