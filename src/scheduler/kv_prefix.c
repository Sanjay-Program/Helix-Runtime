#include "kv_prefix.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int occupied;
    uint64_t tenant_id;
    uint64_t hash;
    uint64_t last_use;
    int refcount;
    uint8_t* data;
    size_t bytes;
} pfx_entry_t;

struct helix_prefix_cache {
    pthread_mutex_t mu;
    helix_prefix_cfg_t cfg;
    pfx_entry_t* entries;
    uint64_t clock;
    uint64_t hits, misses, inserts, evictions;
};

uint64_t helix_prefix_hash(uint64_t tenant_id, uint64_t prev_hash,
                           const int* tokens, size_t n_tokens) {
    /* FNV-1a 64-bit chained across tenant_id + prev_hash + tokens */
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = (const uint8_t*)&tenant_id;
    for (size_t i = 0; i < 8; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    p = (const uint8_t*)&prev_hash;
    for (size_t i = 0; i < 8; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    if (tokens && n_tokens > 0) {
        p = (const uint8_t*)tokens;
        size_t nb = n_tokens * sizeof(int);
        for (size_t i = 0; i < nb; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    }
    return h;
}

helix_status_t helix_prefix_create(const helix_prefix_cfg_t* cfg, helix_prefix_cache_t** out) {
    if (!cfg || !out || cfg->max_blocks == 0 || cfg->bytes_per_block == 0) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_prefix_cache_t* pc = (helix_prefix_cache_t*)calloc(1, sizeof(*pc));
    if (!pc) return HELIX_ERR_NOMEM;
    pc->entries = (pfx_entry_t*)calloc(cfg->max_blocks, sizeof(*pc->entries));
    if (!pc->entries) { free(pc); return HELIX_ERR_NOMEM; }
    pc->cfg = *cfg;
    pthread_mutex_init(&pc->mu, NULL);
    *out = pc;
    return HELIX_OK;
}

void helix_prefix_destroy(helix_prefix_cache_t* pc) {
    if (!pc) return;
    for (size_t i = 0; i < pc->cfg.max_blocks; i++) {
        if (pc->entries[i].data) {
            memset(pc->entries[i].data, 0, pc->entries[i].bytes);
            free(pc->entries[i].data);
        }
    }
    free(pc->entries);
    pthread_mutex_destroy(&pc->mu);
    free(pc);
}

void helix_prefix_stats(const helix_prefix_cache_t* pc, helix_prefix_stats_t* out) {
    if (!pc || !out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&((helix_prefix_cache_t*)pc)->mu);
    out->capacity_blocks = pc->cfg.max_blocks;
    for (size_t i = 0; i < pc->cfg.max_blocks; i++) {
        if (pc->entries[i].occupied) {
            out->used_blocks++;
            if (pc->entries[i].refcount > 0) out->pinned_blocks++;
        }
    }
    out->hits = pc->hits; out->misses = pc->misses;
    out->inserts = pc->inserts; out->evictions = pc->evictions;
    pthread_mutex_unlock(&((helix_prefix_cache_t*)pc)->mu);
}

int helix_prefix_lookup_pin(helix_prefix_cache_t* pc, uint64_t tenant_id,
                            uint64_t hash, const void** out_data, size_t* out_bytes) {
    if (!pc) return 0;
    pthread_mutex_lock(&pc->mu);
    for (size_t i = 0; i < pc->cfg.max_blocks; i++) {
        pfx_entry_t* e = &pc->entries[i];
        if (e->occupied && e->tenant_id == tenant_id && e->hash == hash) {
            e->refcount++;
            e->last_use = ++pc->clock;
            pc->hits++;
            if (out_data) *out_data = e->data;
            if (out_bytes) *out_bytes = e->bytes;
            pthread_mutex_unlock(&pc->mu);
            return 1;
        }
    }
    pc->misses++;
    pthread_mutex_unlock(&pc->mu);
    return 0;
}

void helix_prefix_unpin(helix_prefix_cache_t* pc, uint64_t tenant_id, uint64_t hash) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    for (size_t i = 0; i < pc->cfg.max_blocks; i++) {
        pfx_entry_t* e = &pc->entries[i];
        if (e->occupied && e->tenant_id == tenant_id && e->hash == hash && e->refcount > 0) {
            e->refcount--;
            break;
        }
    }
    pthread_mutex_unlock(&pc->mu);
}

helix_status_t helix_prefix_insert(helix_prefix_cache_t* pc, uint64_t tenant_id,
                                   uint64_t hash, const void* data, size_t bytes) {
    if (!pc || !data || bytes == 0 || bytes > pc->cfg.bytes_per_block) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&pc->mu);
    /* Update if already present for same tenant */
    size_t slot = pc->cfg.max_blocks;
    size_t lru_slot = pc->cfg.max_blocks;
    uint64_t lru_ts = UINT64_MAX;
    for (size_t i = 0; i < pc->cfg.max_blocks; i++) {
        pfx_entry_t* e = &pc->entries[i];
        if (e->occupied && e->tenant_id == tenant_id && e->hash == hash) {
            e->last_use = ++pc->clock;
            pthread_mutex_unlock(&pc->mu);
            return HELIX_OK;
        }
        if (!e->occupied && slot == pc->cfg.max_blocks) slot = i;
        else if (e->occupied && e->refcount == 0 && e->last_use < lru_ts) {
            lru_ts = e->last_use; lru_slot = i;
        }
    }
    if (slot == pc->cfg.max_blocks) {
        if (lru_slot == pc->cfg.max_blocks) {
            pthread_mutex_unlock(&pc->mu);
            return HELIX_ERR_BUSY; /* all blocks pinned */
        }
        slot = lru_slot;
        if (pc->entries[slot].data) {
            memset(pc->entries[slot].data, 0, pc->entries[slot].bytes);
        }
        pc->evictions++;
    }
    pfx_entry_t* dst = &pc->entries[slot];
    if (!dst->data) {
        dst->data = (uint8_t*)malloc(pc->cfg.bytes_per_block);
        if (!dst->data) { pthread_mutex_unlock(&pc->mu); return HELIX_ERR_NOMEM; }
    }
    memcpy(dst->data, data, bytes);
    dst->occupied = 1;
    dst->tenant_id = tenant_id;
    dst->hash = hash;
    dst->bytes = bytes;
    dst->refcount = 0;
    dst->last_use = ++pc->clock;
    pc->inserts++;
    pthread_mutex_unlock(&pc->mu);
    return HELIX_OK;
}
