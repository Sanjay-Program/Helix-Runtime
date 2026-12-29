# Model Manager (`src/platform/helix_model_mgr.{h,c}`)

The Helix 4.2 model manager owns the persistent in-memory model instance inside `helix-server`.

## Lifecycle States

```text
UNLOADED -> LOADING -> READY <-> BUSY -> UNLOADING -> UNLOADED
                 \
                  -> ERROR
```

| State | Meaning |
|---|---|
| `UNLOADED` | No model resident in RAM |
| `LOADING` | Validating and loading GGUF weights + repacking |
| `READY` | Loaded, idle, reusable across incoming requests |
| `BUSY` | Actively serving one or more leased execution turns (`active_requests > 0`) |
| `UNLOADING` | Drained and releasing model memory |
| `ERROR` | Last load failed; `error_msg` populated safely |

## Guarantees

- **Reuse without reload:** Matching requests return the already-loaded `helix_model_t*` and increment `total_reuses`.
- **Unload safety:** `helix_mgr_unload` returns `HELIX_ERR_BUSY` (`HTTP 409`) if `active_requests > 0`.
- **Waiter synchronization:** Concurrent callers observing `LOADING` or `UNLOADING` wait on `pthread_cond_t` instead of spinning or racing.
- **Memory admission:** Rejects loads exceeding `memory_limit_mb` before allocating weights.
- **Idle keep-alive reaper:** Background thread checks idle expiry every second and unloads cleanly once `now - last_used_at >= keep_alive_sec` (when `keep_alive_sec > 0`).
- **Delete protection:** `helix_mgr_is_in_use` prevents deleting a loaded model via `/api/delete` (`HTTP 409`) or `helix rm`.

## Honesty Note on Continuous Batching

Helix 4.2 provides **persistent single-model hosting** with safe request serialization via `gen_mu`. True multi-sequence continuous batching inside `src/gguf/qwen3.c` (mapping per-request paged KV block tables from `kv_paged.c` into attention kernels) is a separate planned milestone (**Helix 4.3**).
