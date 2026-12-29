#include "mem_manager.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct helix_mem_mgr {
    pthread_mutex_t mu;
    helix_mem_pool_stats_t pools[HELIX_MEM_POOL_COUNT];
    helix_mem_evict_fn evict_cb;
    void* evict_user;
};

const char* helix_mem_pool_name(helix_mem_pool_id_t pool) {
    switch (pool) {
        case HELIX_MEM_POOL_HOST_RAM:       return "host_ram";
        case HELIX_MEM_POOL_DEDICATED_VRAM: return "dedicated_vram";
        case HELIX_MEM_POOL_SHARED_IGPU:    return "shared_igpu";
        case HELIX_MEM_POOL_MMAP_WEIGHTS:   return "mmap_weights";
        case HELIX_MEM_POOL_KV_CACHE:       return "kv_cache";
        case HELIX_MEM_POOL_ACTIVATION:     return "activation";
        case HELIX_MEM_POOL_PERSIST_GPU:    return "persist_gpu";
        default:                            return "unknown";
    }
}

const char* helix_placement_name(helix_placement_t placement) {
    switch (placement) {
        case HELIX_PLACE_CPU_ONLY:             return "cpu_only";
        case HELIX_PLACE_FULL_GPU:             return "full_gpu";
        case HELIX_PLACE_HYBRID_OFFLOAD:       return "hybrid_offload";
        case HELIX_PLACE_LAYER_STREAM:         return "layer_stream";
        case HELIX_PLACE_DISTRIBUTED_REQUIRED: return "distributed_required";
        default:                               return "unknown";
    }
}

helix_status_t helix_mem_mgr_create(helix_mem_mgr_t** out) {
    if (!out) return HELIX_ERR_INVALID;
    *out = NULL;
    helix_mem_mgr_t* m = (helix_mem_mgr_t*)calloc(1, sizeof(*m));
    if (!m) return HELIX_ERR_NOMEM;
    pthread_mutex_init(&m->mu, NULL);
    *out = m;
    return HELIX_OK;
}

void helix_mem_mgr_destroy(helix_mem_mgr_t* mgr) {
    if (!mgr) return;
    pthread_mutex_destroy(&mgr->mu);
    free(mgr);
}

helix_status_t helix_mem_set_budget(helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool,
                                    uint64_t budget_bytes) {
    if (!mgr || (int)pool < 0 || pool >= HELIX_MEM_POOL_COUNT) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&mgr->mu);
    mgr->pools[pool].budget_bytes = budget_bytes;
    pthread_mutex_unlock(&mgr->mu);
    return HELIX_OK;
}

void helix_mem_set_evict_cb(helix_mem_mgr_t* mgr, helix_mem_evict_fn fn, void* user) {
    if (!mgr) return;
    pthread_mutex_lock(&mgr->mu);
    mgr->evict_cb = fn;
    mgr->evict_user = user;
    pthread_mutex_unlock(&mgr->mu);
}

helix_status_t helix_mem_reserve(helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool, uint64_t bytes) {
    if (!mgr || (int)pool < 0 || pool >= HELIX_MEM_POOL_COUNT) return HELIX_ERR_INVALID;
    if (bytes == 0) return HELIX_OK;

    pthread_mutex_lock(&mgr->mu);
    helix_mem_pool_stats_t* p = &mgr->pools[pool];
    if (bytes > UINT64_MAX - p->used_bytes) {
        p->denied_count++;
        pthread_mutex_unlock(&mgr->mu);
        return HELIX_ERR_OVERFLOW;
    }
    if (p->budget_bytes > 0 && p->used_bytes + bytes > p->budget_bytes) {
        helix_mem_evict_fn cb = mgr->evict_cb;
        void* user = mgr->evict_user;
        uint64_t need = (p->used_bytes + bytes) - p->budget_bytes;
        if (cb) {
            p->evictions++;
            pthread_mutex_unlock(&mgr->mu);
            (void)cb(pool, need, user);
            pthread_mutex_lock(&mgr->mu);
            p = &mgr->pools[pool];
        }
        if (p->budget_bytes > 0 && p->used_bytes + bytes > p->budget_bytes) {
            p->denied_count++;
            pthread_mutex_unlock(&mgr->mu);
            return HELIX_ERR_NOMEM;
        }
    }
    p->used_bytes += bytes;
    if (p->used_bytes > p->peak_bytes) p->peak_bytes = p->used_bytes;
    if (bytes > p->largest_alloc) p->largest_alloc = bytes;
    p->alloc_count++;
    pthread_mutex_unlock(&mgr->mu);
    return HELIX_OK;
}

helix_status_t helix_mem_release(helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool, uint64_t bytes) {
    if (!mgr || (int)pool < 0 || pool >= HELIX_MEM_POOL_COUNT) return HELIX_ERR_INVALID;
    if (bytes == 0) return HELIX_OK;
    pthread_mutex_lock(&mgr->mu);
    helix_mem_pool_stats_t* p = &mgr->pools[pool];
    if (bytes > p->used_bytes) {
        pthread_mutex_unlock(&mgr->mu);
        return HELIX_ERR_INVALID;
    }
    p->used_bytes -= bytes;
    p->free_count++;
    pthread_mutex_unlock(&mgr->mu);
    return HELIX_OK;
}

helix_status_t helix_mem_get_stats(const helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool,
                                   helix_mem_pool_stats_t* out) {
    if (!mgr || !out || (int)pool < 0 || pool >= HELIX_MEM_POOL_COUNT) return HELIX_ERR_INVALID;
    pthread_mutex_lock(&((helix_mem_mgr_t*)mgr)->mu);
    *out = mgr->pools[pool];
    pthread_mutex_unlock(&((helix_mem_mgr_t*)mgr)->mu);
    return HELIX_OK;
}

uint64_t helix_mem_dedicated_vram_budget(const helix_mem_mgr_t* mgr) {
    if (!mgr) return 0;
    pthread_mutex_lock(&((helix_mem_mgr_t*)mgr)->mu);
    uint64_t v = mgr->pools[HELIX_MEM_POOL_DEDICATED_VRAM].budget_bytes;
    pthread_mutex_unlock(&((helix_mem_mgr_t*)mgr)->mu);
    return v;
}

uint64_t helix_mem_shared_igpu_budget(const helix_mem_mgr_t* mgr) {
    if (!mgr) return 0;
    pthread_mutex_lock(&((helix_mem_mgr_t*)mgr)->mu);
    uint64_t v = mgr->pools[HELIX_MEM_POOL_SHARED_IGPU].budget_bytes;
    pthread_mutex_unlock(&((helix_mem_mgr_t*)mgr)->mu);
    return v;
}

helix_status_t helix_mem_plan_model(const helix_mem_mgr_t* mgr,
                                    uint64_t model_weight_bytes,
                                    uint64_t kv_bytes,
                                    uint64_t overhead_bytes,
                                    int gpu_is_discrete,
                                    int gpu_has_fast_quant_kernels,
                                    helix_mem_plan_t* out) {
    if (!mgr || !out) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (model_weight_bytes > UINT64_MAX - kv_bytes ||
        model_weight_bytes + kv_bytes > UINT64_MAX - overhead_bytes) {
        return HELIX_ERR_OVERFLOW;
    }
    uint64_t total_need = model_weight_bytes + kv_bytes + overhead_bytes;

    helix_mem_pool_stats_t host, vram, shared;
    helix_mem_get_stats(mgr, HELIX_MEM_POOL_HOST_RAM, &host);
    helix_mem_get_stats(mgr, HELIX_MEM_POOL_DEDICATED_VRAM, &vram);
    helix_mem_get_stats(mgr, HELIX_MEM_POOL_SHARED_IGPU, &shared);

    uint64_t host_avail = host.budget_bytes > host.used_bytes ? host.budget_bytes - host.used_bytes : 0;
    uint64_t vram_avail = vram.budget_bytes > vram.used_bytes ? vram.budget_bytes - vram.used_bytes : 0;
    uint64_t sh_avail   = shared.budget_bytes > shared.used_bytes ? shared.budget_bytes - shared.used_bytes : 0;

    if (gpu_is_discrete && vram_avail >= total_need && gpu_has_fast_quant_kernels) {
        out->placement = HELIX_PLACE_FULL_GPU;
        out->gpu_weight_budget = model_weight_bytes;
        out->kv_budget = kv_bytes;
        out->uses_shared_mem = 0;
        snprintf(out->reason, sizeof(out->reason), "Fits entirely in dedicated VRAM with fast GPU kernels");
        return HELIX_OK;
    }
    if (gpu_is_discrete && vram_avail > overhead_bytes + kv_bytes &&
        vram_avail + host_avail >= total_need) {
        uint64_t gpu_w = vram_avail - overhead_bytes - kv_bytes;
        out->placement = HELIX_PLACE_HYBRID_OFFLOAD;
        out->gpu_weight_budget = gpu_w;
        out->cpu_weight_bytes = model_weight_bytes - gpu_w;
        out->kv_budget = kv_bytes;
        out->uses_shared_mem = 0;
        snprintf(out->reason, sizeof(out->reason), "Partial dedicated VRAM offload + host RAM fallback");
        return HELIX_OK;
    }
    if (host_avail >= total_need) {
        out->placement = HELIX_PLACE_CPU_ONLY;
        out->cpu_weight_bytes = model_weight_bytes;
        out->kv_budget = kv_bytes;
        out->uses_shared_mem = (!gpu_is_discrete && sh_avail > 0) ? 1 : 0;
        snprintf(out->reason, sizeof(out->reason),
                 gpu_has_fast_quant_kernels
                     ? "Host RAM fits model; CPU selected for lower shared-memory contention"
                     : "CPU selected: fast quantized GPU kernels unavailable on this device");
        return HELIX_OK;
    }
    if (host_avail + vram_avail >= total_need) {
        out->placement = HELIX_PLACE_LAYER_STREAM;
        out->cpu_weight_bytes = model_weight_bytes;
        out->kv_budget = kv_bytes;
        snprintf(out->reason, sizeof(out->reason), "Exceeds single-pool budget; layer streaming required");
        return HELIX_OK;
    }
    out->placement = HELIX_PLACE_DISTRIBUTED_REQUIRED;
    out->cpu_weight_bytes = model_weight_bytes;
    out->kv_budget = kv_bytes;
    snprintf(out->reason, sizeof(out->reason),
             "Model + KV exceeds single-node memory budgets; multi-GPU/multi-node required");
    return HELIX_OK;
}
