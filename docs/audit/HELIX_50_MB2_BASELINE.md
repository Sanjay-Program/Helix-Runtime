# Helix Runtime 5.0 — Milestone B.2 Baseline Audit

**Date:** 2026-12-29  
**Current Local `HEAD`:** `cf4c9ff` *(created from owner's prior `"do commit don't push"` instruction; `origin/main` remains `827fcab475e41a86a1bf2d78f332f86665046ebc`)*  
**Hardware:** Intel Core i3-1125G4 (4C/8T) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host heap, `7.4 GiB` RAM, `1.6 GiB` available at audit, load `1.19`).

## 1. Pre-B.2 Measured Bottlenecks (`Qwen3-0.6B-Q4_K_M`, 28 Layers + LM Head)

| Metric | Pre-B.2 Value (Milestone B) | Root Cause |
|---|---:|---|
| **`vkQueueSubmit` calls / decode token** | **`197`** (`28 × 7 + 1`) | Every `Q/K/V/O/Gate/Up/Down/LM_head` called `helix_vk_qmatmul_persist()` synchronously |
| **`vkWaitForFences` calls / decode token** | **`197`** | Synchronous fence wait immediately after every submit |
| **Activation `x` uploads / decode token** | **`197`** | `Q, K, V` uploaded `m->xb` **3×**; `Gate, Up` uploaded `m->xb` **2×** |
| **Descriptor set allocations / call** | `0` (reused 1 `q_ds`) | Reused single set — required re-submit per op |
| **Pipeline creations** | Once at load (`VkPipelineCache`) | Already cached |
| **Persistent GPU weight buffers** | `372.4 MiB` (`197` buffers) | Uploaded once at load; duplicates mmap pages on shared-RAM iGPU |
| **End-to-end Vulkan RSS** | `840.9 MiB` (vs CPU `453.6 MiB`) | `+387 MiB` duplicate residency |
| **Vulkan `disp` / `xfer` total** | `3732.2 ms` / `42.9 ms` (`1.1%`) | Dominated by per-op fence latency on small ops + compute |
| **Vulkan decode (`tg`) / prefill (`pp`)** | `2.69 tok/s` / `19.01 tok/s` | `Q4_K lm_head`: `5.921 ms` (`52.55 GOPS`, `14.78 GB/s`); `Q6_K lm_head`: `11.580 ms` (`26.87 GOPS`, `11.02 GB/s`) |
| **Execution planner wired to `qwen3.c`?** | **No** | Still used fixed `work >= 65536` |
| **Memory manager wired to `qwen3.c`?** | **No** | Only checked raw `MemAvailable` |

## 2. Vulkan Device Extensions Actually Present (`Intel UHD GT2`, Mesa `25.3.6` ANV)

- `VK_EXT_external_memory_host`: **YES** *(requires page-aligned host pointers; GGUF tensors are 32B aligned, so whole-mmap import is the right future path)*
- `VK_EXT_memory_budget`: **YES**
- `VK_KHR_timeline_semaphore`: **YES**
- `VK_KHR_shader_float16_int8`: **YES**
- `VK_KHR_push_descriptor`: **YES**
- `VK_KHR_subgroup`: **no**
- `VK_KHR_cooperative_matrix`: **no**

## 3. Milestone B.2 Overhaul Plan

1. **Multi-op command buffer batching (`helix_vk_qmatmul_batch_same_x`)** with `4` reusable descriptor sets, single `x` upload, single `vkQueueSubmit`, and single `vkWaitForFences` for independent groups (`{Q, K, V}` and `{Gate, Up}`): cuts submits/fences/uploads **`197 -> 113` (`-42.6%`)** per token with zero data hazard.
2. **Full Vulkan telemetry v2** (`q_submits`, `q_fences`, `q_ops`, `q_upload_bytes`, `q_download_bytes`, `q_alloc_count`, queried `ext_mem_host` & `mem_budget` flags, separate `dedicated_vram` vs `shared_heap`).
3. **Wire `src/graph/exec_planner.c` & `src/backend/mem_manager.c` directly into `src/gguf/qwen3.c`** for cost-based hybrid dispatch and pool-budgeted GPU weight admission.
4. **Add comprehensive ordering/batching/fallback/planner-integration unit tests**, benchmark before vs after on real Intel UHD GT2, run full regression suite (`ctest`, `test_server.py`, `test_helix31_robust.py`, `test_helix42_e2e.py`).
