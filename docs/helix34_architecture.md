# Helix 3.4 — Multi-Model Native C17 Architecture

Helix 3.4 evolves the Qwen3-specific runtime into a reusable, metadata-driven C17 inference engine while preserving the zero-external-LLM-framework core, scalar references, and `--no-repack` fallback.

```mermaid
flowchart TD
    A["GGUF v2/v3 File (mmap, read-only)"] --> B["Strict GGUF Parser (src/gguf/gguf.c)"]
    B --> C["Architecture Registry (qwen3_arch_spec_t: qwen3, qwen2)"]
    C --> D["Pre-Load Memory Estimator + OS MemAvailable Guard"]
    D --> E["Tokenizer Loader (PCRE2 + BPE)"]
    D --> F["Dynamic KV-Cache (256 -> 512 -> 1024 -> ... -> ctx_max)"]
    B --> G{"p16 Repack Guard (MemAvailable >= file/2 + 384 MiB)"}
    G -- "safe" --> H["64B-aligned Interleaved Q4_K / Q6_K Panels (streamed + MADV_DONTNEED)"]
    G -- "tied embd safe" --> I["Non-releasing output_p16 (keeps token_embd mmap intact)"]
    G -- "low RAM / --no-repack" --> J["Direct mmap K-quant blocks"]
    H --> K["Runtime SIMD Dispatch (CPUID + XCR0: scalar / AVX2 / VNNI)"]
    I --> K
    J --> K
    K --> L["Decode (GEMV, no SW prefetch) / Prefill (Tiled GEMM)"]
    L --> M["Attention (standard / TILE=64 online softmax, F16/F32 KV)"]
    M --> N["Sampler / Exponential-Backoff Adaptive N-Gram Speculative Verifier"]
```

## Subsystems

1. **Architecture Registry (`src/gguf/qwen3.c`, `include/bdna_qwen3.h`):**
   - `bdna_arch_id_t` (`BDNA_ARCH_QWEN3`, `BDNA_ARCH_QWEN2`) backed by `qwen3_arch_spec_t` (`name`, `meta_prefix`, `has_qk_norm`, `allow_qkv_bias`).
   - `bdna_qwen3_estimate_memory()` computes reserved KV, initial dynamic KV (`min(ctx, 256)`), RoPE, scratch, and OS `MemAvailable` before any large allocation occurs.
   - `qwen2` models with `.bias` QKV tensors are explicitly rejected (`BDNA_ERR_UNSUPPORTED`) rather than silently ignoring bias tensors.
2. **Dynamic Layer-Major KV-Cache (`ensure_kv_cap`):**
   - Starts at `min(active_context_length, 256)` tokens and doubles cleanly up to `active_context_length` (`256 → 512 → 1024 → 2048 → 4096`), copying existing KV entries per layer.
   - Preserves zero-overhead layer-major indexing for decode/attention and keeps short runs at `ctx=2048` or `4096` at a fraction of worst-case KV memory.
3. **Tied-Embedding `p16` Guard:**
   - When `output.weight` is absent (`tied_embeddings == 1`, common on `Qwen3-1.7B`/`4B` GGUF exports), `token_embd.weight` remains mmap-backed for row lookups while a separate `output_p16` copy is allocated only when `MemAvailable` has `≥ 512 MiB` headroom.
4. **Hardware-Aligned `p16` Kernels (`src/gguf/qwen_quant_p16.c`):**
   - Removed redundant manual `_mm_prefetch` instructions in `gemv_q4k_p16` and `gemv_q6k_p16_dst` after microbenchmarking showed Tiger Lake-LP's hardware prefetcher delivers **`+7.1%`** higher `Q6_K` output-head throughput (`22.43` vs `20.91 GB/s`) and **`+11.4%`** higher `Q4_K` throughput (`43.67` vs `39.19 GB/s`).
5. **Exponential-Backoff Adaptive Speculative Decoding (`src/cli/helix_cli.c`):**
   - Starts conservative (`cur_draft = min(4, spec_draft)`), uses exponential cooldown (`4 → 8 → 16 → 32`) on persistent `< 25%` acceptance streaks, resets `backoff_lvl = 0` on `≥ 50%` acceptance, and preserves exact greedy output vs ordinary Helix.
6. **CLI (`src/cli/helix_cli.c`):**
   - Added `--model-info` (alias for `inspect`, with host RAM feasibility table for `ctx=512/2048/4096`) and `--benchmark` (alias for `benchmark`).
   - `[load]` reports `arch`, `tied`, `kv(alloc/res MiB)`, `scratch`, `repack`, `file`, and `avail`.
