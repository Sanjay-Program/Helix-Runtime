# Helix Runtime 5.0 — Unified Memory Manager

**Header:** `src/backend/mem_manager.h`  
**Implementation:** `src/backend/mem_manager.c`

## Memory Pools

Every allocation class is tracked separately under its own thread-safe budget:

| Pool ID | Meaning |
|---|---|
| `HELIX_MEM_POOL_HOST_RAM` | General host allocations (repacked weights, scratch, runtime state) |
| `HELIX_MEM_POOL_DEDICATED_VRAM` | True discrete GPU VRAM (**never** includes shared system memory) |
| `HELIX_MEM_POOL_SHARED_IGPU` | Integrated GPU heap backed by system RAM (e.g., `5.54 GiB` on Intel UHD GT2) |
| `HELIX_MEM_POOL_MMAP_WEIGHTS` | File-backed memory-mapped checkpoint pages |
| `HELIX_MEM_POOL_KV_CACHE` | Sequence KV-cache pages/buffers |
| `HELIX_MEM_POOL_ACTIVATION` | Intermediate tensor / batch activations |
| `HELIX_MEM_POOL_PERSIST_GPU` | Persistent GPU-resident weight buffers |

## Guarantees

1. **No shared-RAM misreporting:** `helix_mem_dedicated_vram_budget()` explicitly returns only `DEDICATED_VRAM`; `helix_mem_shared_igpu_budget()` reports `SHARED_IGPU`.
2. **Admission control & overflow protection:** `helix_mem_reserve()` guards against `uint64_t` overflow, invokes an optional eviction callback once when over budget, and returns `HELIX_ERR_NOMEM` if the budget still cannot be satisfied.
3. **Honest placement plans (`helix_mem_plan_model`):** Classifies a model as `FULL_GPU`, `HYBRID_OFFLOAD`, `CPU_ONLY`, `LAYER_STREAM`, or `DISTRIBUTED_REQUIRED` based on actual pool budgets, whether the GPU is discrete, and whether fast quantized GPU kernels are available.
4. **Thread safety & zero global state:** All state lives inside an opaque `helix_mem_mgr_t` protected by a `pthread_mutex_t`.

## Status

- **Implemented & unit-tested** (`tests/test_helix50_foundation.c`).
- **Pending wiring (Milestone B):** connect `helix_mem_mgr_t` into `src/gguf/qwen3.c`, `src/backend/vulkan/vulkan_backend.c` zero-copy host-memory import, and `src/platform/helix_batch_engine.c` for live runtime eviction.
