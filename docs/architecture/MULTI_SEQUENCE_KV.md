# Helix Runtime 4.3 — Multi-Sequence KV Ownership & Memory Safety

## 1. Per-Sequence KV Cache (`bdna_qwen3_seq_t`)

Each concurrent request creates an independent sequence handle tied to the loaded `bdna_qwen3_model_t`:

```c
struct bdna_qwen3_seq {
    bdna_qwen3_model_t* model;
    uint64_t tenant_id;
    uint64_t req_id;
    void* k_cache;         /* [n_layers][kv_cap][kv_dim], F16 or F32 */
    void* v_cache;         /* [n_layers][kv_cap][kv_dim], F16 or F32 */
    int kv_cap;            /* starts at min(max_ctx, 256), doubles on demand */
    int cur_pos;           /* independent sequence position */
    int max_ctx;           /* bounded by model active_context_length */
    uint64_t alloc_bytes;  /* exact committed KV bytes */
};
```

## 2. Isolation & Security Guarantees

1. **Disjoint buffers:** No two sequences ever share `k_cache` or `v_cache` pointers.
2. **Owner metadata:** Every sequence records `(tenant_id, req_id)` matching scheduler admission.
3. **Zero on release:** `bdna_qwen3_seq_destroy()` explicitly zeroes (`memset`) all K/V bytes before calling `free()`, preventing residual prompt tokens from leaking into future allocations.
4. **Dynamic growth with hard cap:** Starts at `min(max_ctx, 256)` tokens and doubles up to `max_ctx` (never exceeds `cfg.active_context_length`).
5. **Bounded admission:** `kv_pool` block reservation in `batch_scheduler.c` and model-level active sequence tracking reject excess requests cleanly with `HELIX_ERR_NOMEM` / `HELIX_ERR_BUSY` (`HTTP 503` / `429`).

## 3. Attention Compatibility

- Supports both `BDNA_KV_F16` and `BDNA_KV_F32`.
- Supports both `BDNA_ATTN_STANDARD` (F16C/AVX2 softmax) and `BDNA_ATTN_ONLINE` (tiled `TILE=64` online softmax).
- Supports GQA (`n_heads / n_kv_heads`) and Q/K RMSNorm identically to the single-sequence path.
- Single-sequence `bdna_qwen3_forward` passes `k_cache = m->k_cache`, `v_cache = m->v_cache`, `kv_cap = m->kv_cap`, ensuring identical numerical kernels across both paths!

## 4. Memory Accounting (`Qwen3-0.6B`, `f16` KV)

| Context Capacity | KV Bytes / Sequence | 4 Sequences | 8 Sequences |
|---|---:|---:|---:|
| `256` tokens (initial) | `28 MiB` | `112 MiB` | `224 MiB` |
| `512` tokens | `56 MiB` | `224 MiB` | `448 MiB` |
| `1024` tokens | `112 MiB` | `448 MiB` | `896 MiB` |
| `2048` tokens | `224 MiB` | `896 MiB` | `1.75 GiB` |

*(Actual bytes are tracked dynamically per sequence and freed/zeroed immediately on completion, cancellation, or client disconnect.)*
