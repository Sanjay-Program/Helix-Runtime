# Helix Runtime 5.0 — GPU Command Execution (Milestone B.2)

**Files:** `src/backend/backend.h`, `src/backend/vulkan/vulkan_backend.c`, `src/gguf/qwen3.c`

## Previous Architecture (Helix 4.5 / 5.0-MB)

Every single projection (`Q`, `K`, `V`, `O`, `Gate`, `Up`, `Down`, `LM head`) called `helix_vk_qmatmul_persist()` synchronously:
- `197` `vkQueueSubmit` calls per decode token (`28 × 7 + 1`)
- `197` `vkWaitForFences` calls per decode token
- `197` host→GPU activation `memcpy` uploads per token (`Q/K/V` uploaded `m->xb` **3×**; `Gate/Up` uploaded `m->xb` **2×**)

## New Command-Buffer Batching Architecture (Milestone B.2)

`helix_vk_qmatmul_batch_same_x(ctx, x, x_bytes, ops, n_ops)` records up to `HELIX_VK_MAX_BATCH_OPS` (`4`) independent quantized projections sharing the same activation vector `x` into:
- **4 pre-allocated reusable descriptor sets** (`q_ds[0..3]`, zero per-op `vkAllocateDescriptorSets`)
- **1** host→GPU `memcpy(x_map, x, x_bytes)`
- **Non-overlapping 256-byte-aligned output slices** inside persistent `y_buf` (satisfies `minStorageBufferOffsetAlignment` across GPU vendors)
- **1** `vkBeginCommandBuffer` → `n_ops` dispatches → `vkEndCommandBuffer`
- **1** `vkQueueSubmit` + **1** `vkWaitForFences`
- Safe atomic CPU fallback on any error or `VK_ERROR_DEVICE_LOST` (`dev_lost = 1`)

Wired in `src/gguf/qwen3.c` via `project_group_vk()` across `forward()`, `prefill_impl()`, and `bdna_qwen3_step_batch()`:
- `{attn_q, attn_k, attn_v}` → **1** submit + **1** fence + **1** `x` upload
- `{ffn_gate, ffn_up}` → **1** submit + **1** fence + **1** `x` upload

## Measured Impact (`Qwen3-0.6B-Q4_K_M`, `Intel UHD GT2`)

- `vkQueueSubmit` / token: **`197 -> 113` (`-42.6%`)** (`1,576 -> 904` across prefill + 7 decode steps)
- `vkWaitForFences` / token: **`197 -> 113` (`-42.6%`)**
- Total Vulkan dispatch time: **`3732.2 ms -> 2335.7 ms` (`-37.4%` vs MB, `-44.8%` vs Helix 4.5)**
- Full-GPU Vulkan decode: **`2.69 -> 4.38 tok/s` (`+62.8%`)**
- Full-GPU Vulkan prefill: **`19.01 -> 29.89 tok/s` (`+57.2%`)**

## Remaining Opportunity

Further reducing submits from `113 -> ~29` (1 per layer) or `1` (full forward graph) requires moving RMSNorm, RoPE, causal attention, and SiLU·mul into GPU SPIR-V shaders with `VkMemoryBarrier` between dependent stages.
