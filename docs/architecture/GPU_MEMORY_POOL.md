# Helix Runtime 5.0 — GPU Memory Pool & Extension Audit (Milestone B.2)

**Files:** `src/backend/vulkan/vulkan_backend.c`, `src/backend/mem_manager.{h,c}`, `src/gguf/qwen3.c`

## Persistent Buffer Architecture

- **Weight residency:** All supported `Q4_K`, `Q6_K`, and `Q8_0` layer weights plus `output.weight` upload **once** at model load (`372.4 MiB` for `Qwen3-0.6B-Q4_K_M`, zero per-token uploads).
- **Activation/output scratch:** Pre-sized persistently at load to hold the largest batched group (`max(q_dim + 2*kv_dim, 2*intermediate_size, vocab_size)` aligned by 256B per slice), mapped persistently (`x_map`, `y_map`), zero per-op allocations.
- **Unified Memory Manager wiring:** `src/gguf/qwen3.c` creates `m->mem_mgr`, tracks `MMAP_WEIGHTS`, `HOST_RAM` (repacked `p16`), `DEDICATED_VRAM`, `SHARED_IGPU`, and `PERSIST_GPU`, and enforces admission control before every persistent GPU buffer upload.
  - Verified live: `ded_vram = 0.0 MiB`, `shared = 5677.1 MiB`, `mem_mgr_persist_used = 372.4 MiB == persist_bytes`.

## Real Vulkan Extension Discovery (`Intel UHD GT2`, Mesa `25.3.6` ANV)

Queried dynamically via `vkEnumerateDeviceExtensionProperties` (zero compile-time headers):

| Extension | Present on Host? | Usage Status |
|---|---|---|
| `VK_EXT_external_memory_host` | **YES** | Probed & reported; whole-mmap zero-copy import deferred (GGUF tensor offsets are 32B aligned, not 4096B page aligned) |
| `VK_EXT_memory_budget` | **YES** | Probed & reported; live budget query planned |
| `VK_KHR_push_descriptor` | **YES** | Probed & reported; core 4-set reusable descriptor pool used for maximum driver portability |
| `VK_KHR_timeline_semaphore` | **YES** | Probed & reported; reusable fence used across batched submits |
| `VK_KHR_shader_float16_int8` | **YES** | Probed on host |
| `VK_KHR_subgroup` | **no** | Not used |
| `VK_KHR_cooperative_matrix` | **no** | Not used |

## Honest Memory Note

In `BDNA_GPU_VULKAN` and `BDNA_GPU_HYBRID`, RSS is `~825–838 MiB` vs CPU `453.7 MiB` because persistent Vulkan buffers (`372.4 MiB`) duplicate the mmap pages on this shared-RAM iGPU. Importing the whole page-aligned GGUF mmap via `VK_EXT_external_memory_host` (and lazy-uploading only when `exec_planner` selects GPU) are the top follow-up memory wins.
