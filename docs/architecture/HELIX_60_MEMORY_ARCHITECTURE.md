# Helix Runtime 6.0 — Memory & KV Cache Architecture

## Pools (`src/backend/mem_manager.h`)
| Pool | Purpose | Reporting Rule |
|---|---|---|
| `HOST_RAM` | Scratch, CPU KV, active buffers | Separate from GPU |
| `DEDICATED_VRAM` | Discrete GPU VRAM (`cudaMalloc`) | Never inflated with shared RAM |
| `SHARED_IGPU` | Integrated GPU host-visible RAM (`Intel UHD GT2`) | Explicitly marked `mem_is_shared=1` (`5,677.1 MiB` heap, `0.0 MiB` dedicated) |
| `MMAP_WEIGHTS` | Zero-copy mmap GGUF / Safetensors | OS page-cache backed |
| `KV_CACHE` | Paged / dynamic KV allocations | Bounded by `active_context_length` |
| `PERSIST_GPU` | Persistent GPU weight buffers (`372.6 MiB` for `Qwen3-0.6B-Q4_K_M`) | Tracked identically in Vulkan & `mem_mgr` |

## KV Cache Subsystems
1. **Dynamic F16/F32 KV (`src/gguf/qwen3.c`):** grows lazily from `256` tokens to `active_context_length`.
2. **Paged KV Pool (`src/scheduler/kv_paged.c`):** tenant- and request-scoped ownership with zero-on-free isolation.
3. **Prefix Cache (`src/scheduler/kv_prefix.c`):** tenant-scoped chain-hashed LRU with refcount pinning.
4. **MLA Compressed KV (`src/scheduler/kv_mla.c`):** DeepSeek-V2/V3 latent `(c_kv, k_pe)` cache (`71.1×` theoretical ratio at DeepSeek-V3 dims), executed in `src/model/moe_runner.c`.
5. **CUDA Paged FP16 KV (`helix_cu_paged_gqa_attn_f16`):** implemented for GPU-resident paged attention *(NOT `nvcc`/HW-tested)*.
6. **Overflow-safe estimator:** `helix_cuda_estimate_paged_kv_bytes()` unit-tested in `test_helix60_core`.
