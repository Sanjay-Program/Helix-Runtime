#define _POSIX_C_SOURCE 200809L
#include "kv_paged.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int in_use;
    uint64_t tenant_id;
    uint64_t req_id;
} kv_meta_t;

struct helix_kv_pool {
    pthread_mutex_t mu;
    size_t n_blocks;
    size_t block_tokens;
    size_t block_bytes;
    uint8_t* data;
    kv_meta_t* meta;
    size_t used_blocks;
    size_t peak_used;
    uint64_t alloc_count;
    uint64_t free_count;
    uint64_t denied_count;
};

helix_status_t helix_kv_pool_create(const helix_kv_pool_cfg_t* cfg, helix_kv_pool_t** out) {
    if (!cfg || !out || cfg->n_blocks == 0 || cfg->block_tokens == 0 || cfg->bytes_per_token == 0)
        return HELIX_ERR_INVALID;
    *out = NULL;
    if (cfg->block_tokens > SIZE_MAX / cfg->bytes_per_token) return HELIX_ERR_OVERFLOW;
    size_t blk_bytes = cfg->block_tokens * cfg->bytes_per_token;
    if (cfg->n_blocks > SIZE_MAX / blk_bytes) return HELIX_ERR_OVERFLOW;
    size_t total = cfg->n_blocks * blk_bytes;

    helix_kv_pool_t* p = (helix_kv_pool_t*)calloc(1, sizeof(*p));
    if (!p) return HELIX_ERR_NOMEM;
    p->data = (uint8_t*)calloc(1, total);
    p->meta = (kv_meta_t*)calloc(cfg->n_blocks, sizeof(kv_meta_t));
    if (!p->data || !p->meta) {
        free(p->data); free(p->meta); free(p);
        return HELIX_ERR_NOMEM;
    }
    p->n_blocks = cfg->n_blocks;
    p->block_tokens = cfg->block_tokens;
    p->block_bytes = blk_bytes;
    pthread_mutex_init(&p->mu, NULL);
    *out = p;
    return HELIX_OK;
}

void helix_kv_pool_destroy(helix_kv_pool_t* p) {
    if (!p) return;
    if (p->data) {
        memset(p->data, 0, p->n_blocks * p->block_bytes);
        free(p->data);
    }
    free(p->meta);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

void helix_kv_pool_stats(const helix_kv_pool_t* p, helix_kv_pool_stats_t* out) {
    if (!p || !out) return;
    helix_kv_pool_t* mp = (helix_kv_pool_t*)p;
    pthread_mutex_lock(&mp->mu);
    out->total_blocks = mp->n_blocks;
    out->used_blocks = mp->used_blocks;
    out->peak_used_blocks = mp->peak_used;
    out->total_bytes = mp->n_blocks * mp->block_bytes;
    out->used_bytes = mp->used_blocks * mp->block_bytes;
    out->alloc_count = mp->alloc_count;
    out->free_count = mp->free_count;
    out->denied_count = mp->denied_count;
    pthread_mutex_unlock(&mp->mu);
}

helix_status_t helix_kv_alloc_block(helix_kv_pool_t* p, uint64_t tenant_id,
                                    uint64_t req_id, uint32_t* out_block_id) {
    if (!p || !out_block_id) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&p->mu);
    for (size_t i = 0; i < p->n_blocks; i++) {
        if (!p->meta[i].in_use) {
            p->meta[i].in_use = 1;
            p->meta[i].tenant_id = tenant_id;
            p->meta[i].req_id = req_id;
            p->used_blocks++;
            if (p->used_blocks > p->peak_used) p->peak_used = p->used_blocks;
            p->alloc_count++;
            *out_block_id = (uint32_t)i;
            pthread_mutex_unlock(&p->mu);
            return HELIX_OK;
        }
    }
    p->denied_count++;
    pthread_mutex_unlock(&p->mu);
    return HELIX_ERR_NOMEM;
}

helix_status_t helix_kv_free_block(helix_kv_pool_t* p, uint64_t tenant_id,
                                   uint64_t req_id, uint32_t block_id) {
    if (!p || block_id >= p->n_blocks) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&p->mu);
    kv_meta_t* m = &p->meta[block_id];
    if (!m->in_use || m->tenant_id != tenant_id || m->req_id != req_id) {
        pthread_mutex_unlock(&p->mu);
        return HELIX_ERR_INVALID;
    }
    /* Zero page bytes on release to prevent any cross-tenant data leakage. */
    memset(p->data + (size_t)block_id * p->block_bytes, 0, p->block_bytes);
    m->in_use = 0;
    m->tenant_id = 0;
    m->req_id = 0;
    p->used_blocks--;
    p->free_count++;
    pthread_mutex_unlock(&p->mu);
    return HELIX_OK;
}

size_t helix_kv_free_request(helix_kv_pool_t* p, uint64_t tenant_id, uint64_t req_id) {
    if (!p) return 0;
    size_t freed = 0;
    pthread_mutex_lock(&p->mu);
    for (size_t i = 0; i < p->n_blocks; i++) {
        kv_meta_t* m = &p->meta[i];
        if (m->in_use && m->tenant_id == tenant_id && m->req_id == req_id) {
            memset(p->data + i * p->block_bytes, 0, p->block_bytes);
            m->in_use = 0;
            m->tenant_id = 0;
            m->req_id = 0;
            p->used_blocks--;
            p->free_count++;
            freed++;
        }
    }
    pthread_mutex_unlock(&p->mu);
    return freed;
}

uint8_t* helix_kv_block_ptr(helix_kv_pool_t* p, uint64_t tenant_id,
                            uint64_t req_id, uint32_t block_id, size_t* out_bytes) {
    if (!p || block_id >= p->n_blocks) return NULL;
    pthread_mutex_lock(&p->mu);
    kv_meta_t* m = &p->meta[block_id];
    if (!m->in_use || m->tenant_id != tenant_id || m->req_id != req_id) {
        pthread_mutex_unlock(&p->mu);
        return NULL;
    }
    if (out_bytes) *out_bytes = p->block_bytes;
    uint8_t* ptr = p->data + (size_t)block_id * p->block_bytes;
    pthread_mutex_unlock(&p->mu);
    return ptr;
}
