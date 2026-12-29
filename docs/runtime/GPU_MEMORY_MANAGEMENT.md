# GPU Memory Management (`src/backend/`)

## Integrated vs Discrete Memory Model

- **Integrated GPUs (e.g., Intel UHD Graphics GT2):** Report `mem_is_shared = 1` (`5.54 GiB` heap backed by system DRAM). Vulkan buffers prefer `HOST_VISIBLE | HOST_COHERENT` memory to avoid double-copying weights/activations across unified RAM.
- **Discrete GPUs (future CUDA/ROCm/dGPU Vulkan):** Report `mem_is_shared = 0`; explicit staging/async transfers and VRAM admission apply.

## Allocation & Lifecycle Guarantees

- Every `helix_bk_alloc()` pairs strictly with `helix_bk_free()`; CPU buffers are explicitly zeroed (`memset`) on free.
- Vulkan compute buffers are released on every return path (including OOM/error paths).
- `helix_bk_ctx_close()` calls `vkDeviceWaitIdle` before destroying pipelines, shader modules, descriptor pools, command pools, device, and instance.
- Multi-sequence KV caches remain owned per `(tenant_id, req_id)` sequence in `qwen3.c` (`bdna_qwen3_seq_destroy()` zeroes all K/V bytes before free).
- `memory_limit_mb` / `--low-memory` caps context length, keep-alive, and admission safely on 8 GB hosts.
