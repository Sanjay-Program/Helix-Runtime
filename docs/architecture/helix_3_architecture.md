# Helix 3.0 Architecture

Helix 3.0 preserves the existing C17 runtime, public headers, and zero-external-framework core while introducing cleanly separated layers for kernel capability dispatch, optional online weight repacking, tiled prefill/decode execution, and future architecture plugins.

```mermaid
flowchart TD
    A["GGUF Model File (mmap, read-only)"] --> B["Strict GGUF Frontend (bdna_gguf)"]
    B --> C["Model Config & Tensor Registry"]
    B --> D["Tokenizer (PCRE2 + BPE)"]
    C --> E{"Optional Online Repack (--repack)"}
    E -- "off (low-RAM default)" --> F["Direct mmap K-quant blocks (411 MiB RSS)"]
    E -- "on (throughput mode)" --> G["64B-aligned Interleaved Q4_K / Q6_K Panels"]
    F --> H["Adaptive Kernel Dispatch (CPUID + XCR0)"]
    G --> H
    H --> I["Decode Engine (GEMV, 1 tok, F16C KV)"]
    H --> J["Prefill Engine (1-pass Tiled GEMM, N tok)"]
    I --> K["F16/F32 KV-Cache + Online Softmax Attention"]
    J --> K
    K --> L["Sampler / Optional N-gram Speculative Verifier"]
```

## Core Subsystems

1. **Compute Engine (`src/gguf/qwen_quant*.c`):**
   - **Scalar reference:** Always retained for correctness parity.
   - **AVX2+FMA (`qwen_quant_avx2.c`):** Isolated TU with F32 and `maddubs_epi16` integer paths.
   - **AVX-512VL+VNNI (`qwen_quant_vnni.c`):** Pure 256-bit `VPDPBUSD` (`Q4_K`) to avoid ZMM downclocking, 512-bit `Q6_K`, branchless `Q5_K`.
   - **Experimental AVX-512VBMI LUT (`VPERMB`) prototype:** Benchmarked independently against VNNI before any production wiring.
2. **Memory Modes:**
   - **Streamed `p16` repacked mode (default on VNNI):** Converts 32 panels (512 rows) at a time with immediate `madvise(MADV_DONTNEED)` on consumed mmap pages (`430.0 MiB` peak RSS, `427.9 MiB` steady PSS, `14.7 MiB` file-backed — **`0.58×` of `llama.cpp`'s `746.8 MiB`**).
   - **Zero-copy mmap mode (`--no-repack`):** Lowest memory fallback (`412.2 MiB` peak RSS).
3. **Separated & Parallelized Execution Paths:**
   - **Decode (`bdna_qwen3_forward`):** `p16` GEMV, zero heap allocation inside token loop, AVX2+FMA `rmsnorm`/`silu_mul`/`Q8_K`, F16C KV store, **parallel head attention** (`attend_one_parallel`), NTA prefetch for large `Q6_K` `output.weight`.
   - **Prefill (`bdna_qwen3_prefill` / `bdna_qwen3_prefill_logits`):** Single-pass `p16` GEMM (`16×8` `Q4_K`, `16×4` `Q6_K`), explicit `qwen3_warg_t` worker IDs, `pool_for_mode` strided load-balanced causal attention.
4. **Attention Engine:**
   - `--attn standard`: F16C-accelerated causal dot product + AVX2 minimax softmax.
   - `--attn online`: Tiled (`TILE=64`) online-softmax Flash-style CPU attention (`O(1)` score memory, partial tiles, `F16`/`F32` KV, verified to `ctx=4096`).
5. **Optional Adaptive Lossless N-Gram Speculative Decoding (`--spec-ngram`, `--spec-adaptive` / `--spec-fixed`):**
   - Zero extra model RAM; scans prompt + generated history for recent `n`-gram matches, verifies `d+1` tokens in one batched `bdna_qwen3_prefill_logits` pass, and rewinds KV position via `bdna_qwen3_set_pos` for bit-exact greedy equivalence.
   - Helix 3.3 adds an adaptive controller tracking EMA acceptance rate (`ema_acc`), dynamically tuning `cur_n` (`2..spec_n`) and `cur_draft` (`2..spec_draft`), and triggering `cooldown = 4` backoffs after 2 consecutive `< 25%` verifications (peaking at `2.24×` on `repeated_chat`, beating `--spec-fixed` on 5/6 workloads).
6. **Threading:**
   - Persistent pthread pool with adaptive spin-wait and Dekker `memory_order_seq_cst` wakeup protocol.
   - Verified bit-exact (`worst_diff = 0.0`) across `48/48` irregular token counts (`L=1..65`) on `1T/2T/3T/4T`.
7. **Future ABI Boundary:**
   - C17 remains the performance core; Rust orchestration or experimental Blood kernels may sit outside a versioned C ABI once core CPU throughput stabilizes.
