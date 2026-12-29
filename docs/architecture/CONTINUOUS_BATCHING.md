# Helix Runtime 4.3 — Continuous Batching Architecture

## 1. Stage 1 Audit: Single-Sequence Coupling in Helix 4.2

Before modifying code, we audited the exact serialization points across the runtime and server:

| File | Location | Single-Sequence Assumption |
|---|---|---|
| `server/helix_server.c` | `handle_generate` | Holds `gen_mu` across the entire `helix_prefill → decode` loop of one request |
| `src/runtime/helix_runtime.c` | `helix_model` | Holds `exec_mu` around every `bdna_qwen3_prefill` / `bdna_qwen3_forward` call |
| `src/gguf/qwen3.c` | `struct bdna_qwen3_model` | Stores a single contiguous `(k_cache, v_cache)`, single `kv_cap`, and single `cur_pos` |
| `src/gguf/qwen3.c` | `ensure_kv_cap`, `kv_store`, `attend_head_range` | Hard-wire reads/writes to `m->k_cache` / `m->v_cache` |
| `src/gguf/qwen3.c` | `bdna_qwen3_forward`, `prefill_impl` | Mutate global `m->cur_pos` and single-request `m->logits` |
| `src/scheduler/kv_paged.c` | `helix_kv_pool_t` | Tracks owner-tagged zeroed pages, but was never read/written by `qwen3.c` |
| `src/scheduler/batch_scheduler.c` | `helix_scheduler_t` | Fair round-robin queue with deadlines/cancel, but server only called `submit`/`complete_step` around `gen_mu` |

## 2. True Iteration-Level Continuous Batching Design (Helix 4.3)

`qwen3.c` already executes every weight matrix (`attn_q/k/v`, `attn_output`, `ffn_gate/up/down`, `output_weight`) through `project_batch()` on `n_tok` activation rows using the weight-stationary `p16` AVX-512 VNNI / AVX2 / scalar kernels.

Helix 4.3 introduces **sequence-aware batched execution**:

1. **Isolated per-sequence KV handles (`bdna_qwen3_seq_t`):** Each active request owns its own `(k_cache, v_cache)` (zeroed on destroy), `kv_cap`, `cur_pos`, `(tenant_id, req_id)` owner tag, token history, sampling state, stop conditions, and cancellation token.
2. **Unified batched step (`bdna_qwen3_step_batch`):** Accepts `n_items` tokens (up to `batch_size`, default `32`), where **each token entry specifies `(seq, token_id, pos, want_logits)`**:
   - **Shared weight projections:** RMSNorm, QKV, O, Gate, Up, Down, and LM-head run as **single batched `p16` GEMMs across all active sequences simultaneously** — loading every model weight matrix from DRAM **once per step** instead of `S` times!
   - **Isolated attention:** Q/K RMSNorm, RoPE (at each token's own `pos`), KV store (into `seq->k_cache`/`seq->v_cache`), and GQA causal attention run strictly against each token's own sequence KV cache.
   - **Zero cross-request leakage:** Tokens from sequence A never read or write sequence B's KV buffers.
3. **Selective LM-head evaluation:** Only tokens with `want_logits != 0` (the final prefill token of a prompt or each active decode step) pay for the expensive `vocab_size` output projection (`151,936` rows on Qwen3!).
4. **Mixed prefill + decode (iteration-level scheduling):** Newly admitted requests join the very next batch iteration alongside active decode sequences (bounded prefill chunks prevent long prompts from starving short decodes). Finished, cancelled, or disconnected sequences are immediately evicted and their KV memory zeroed and reclaimed.

## 3. Why This Replaces `gen_mu` Safely

- Instead of multiple HTTP threads racing on shared model scratch buffers, a **single batch engine coordinator** owns `m->b_*` scratch and executes `bdna_qwen3_step_batch`.
- HTTP request threads only submit jobs, wait on their own per-request condition variable/queue for streamed tokens, and signal their own atomic `helix_cancel_token_t` on disconnect.
- Model weights remain read-only and shared across all active sequences.
- All legacy single-request APIs (`bdna_qwen3_forward`, `bdna_qwen3_prefill`, `bdna_qwen3_prefill_logits`) remain intact and unchanged.

## 4. Hardware Budget (8 GB Laptop)

- Default `max_active_seqs = 4` (configurable up to `8` for `Qwen3-0.6B`).
- Each `Qwen3-0.6B` sequence (`f16` KV) starts at `256` tokens (`~28 MiB` at `ctx=256`, `56 MiB` at `ctx=512`, doubling dynamically only as needed).
- Admission control checks `max_active_seqs`, `max_queue`, and optional `memory_limit_mb` / `kv_pool` blocks before accepting a sequence.
