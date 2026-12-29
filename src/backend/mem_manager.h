#ifndef HELIX_MEM_MANAGER_H
#define HELIX_MEM_MANAGER_H

#include "helix/runtime.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HELIX_MEM_POOL_HOST_RAM       = 0,
    HELIX_MEM_POOL_DEDICATED_VRAM = 1,
    HELIX_MEM_POOL_SHARED_IGPU    = 2, /* Shared system RAM — NEVER reported as dedicated VRAM */
    HELIX_MEM_POOL_MMAP_WEIGHTS   = 3,
    HELIX_MEM_POOL_KV_CACHE       = 4,
    HELIX_MEM_POOL_ACTIVATION     = 5,
    HELIX_MEM_POOL_PERSIST_GPU    = 6,
    HELIX_MEM_POOL_COUNT
} helix_mem_pool_id_t;

typedef enum {
    HELIX_PLACE_CPU_ONLY             = 0,
    HELIX_PLACE_FULL_GPU             = 1,
    HELIX_PLACE_HYBRID_OFFLOAD       = 2,
    HELIX_PLACE_LAYER_STREAM         = 3,
    HELIX_PLACE_DISTRIBUTED_REQUIRED = 4
} helix_placement_t;

typedef struct {
    uint64_t budget_bytes;       /* 0 = unlimited */
    uint64_t used_bytes;
    uint64_t peak_bytes;
    uint64_t alloc_count;
    uint64_t free_count;
    uint64_t denied_count;
    uint64_t largest_alloc;
    uint64_t evictions;
} helix_mem_pool_stats_t;

typedef struct {
    helix_placement_t placement;
    uint64_t gpu_weight_budget;
    uint64_t cpu_weight_bytes;
    uint64_t kv_budget;
    int uses_shared_mem;
    char reason[192];
} helix_mem_plan_t;

typedef int (*helix_mem_evict_fn)(helix_mem_pool_id_t pool, uint64_t needed_bytes, void* user);

typedef struct helix_mem_mgr helix_mem_mgr_t;

const char* helix_mem_pool_name(helix_mem_pool_id_t pool);
const char* helix_placement_name(helix_placement_t placement);

helix_status_t helix_mem_mgr_create(helix_mem_mgr_t** out);
void helix_mem_mgr_destroy(helix_mem_mgr_t* mgr);

helix_status_t helix_mem_set_budget(helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool,
                                    uint64_t budget_bytes);
void helix_mem_set_evict_cb(helix_mem_mgr_t* mgr, helix_mem_evict_fn fn, void* user);

/* Thread-safe admission control. Triggers eviction callback once if configured. */
helix_status_t helix_mem_reserve(helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool, uint64_t bytes);
helix_status_t helix_mem_release(helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool, uint64_t bytes);
helix_status_t helix_mem_get_stats(const helix_mem_mgr_t* mgr, helix_mem_pool_id_t pool,
                                   helix_mem_pool_stats_t* out);

/* Dedicated VRAM only — explicitly excludes HELIX_MEM_POOL_SHARED_IGPU. */
uint64_t helix_mem_dedicated_vram_budget(const helix_mem_mgr_t* mgr);
uint64_t helix_mem_shared_igpu_budget(const helix_mem_mgr_t* mgr);

/* Compute honest memory-aware model placement plan. */
helix_status_t helix_mem_plan_model(const helix_mem_mgr_t* mgr,
                                    uint64_t model_weight_bytes,
                                    uint64_t kv_bytes,
                                    uint64_t overhead_bytes,
                                    int gpu_is_discrete,
                                    int gpu_has_fast_quant_kernels,
                                    helix_mem_plan_t* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_MEM_MANAGER_H */
