# Helix Runtime 4.0 — System Overview (M0 Baseline)

**Baseline Checkout:** `main` @ `30ddab8` (`origin/main` synced; no branch switched during M0)  
**Version:** `0.1.0-experimental` (`CMakeLists.txt`: `project(bdna VERSION 0.1.0 LANGUAGES C)`)

## Current Architecture

Helix Runtime is a native C17 CPU-first inference engine (`libbdna.a`, `libbdna.so`, `helix` CLI) with zero mandatory GPU, PyTorch, or `llama.cpp`/GGML linkage. Only runtime link dependencies are system `libpcre2-8` (`BSD-3-Clause`), POSIX `pthread`, and `libm` (OpenMP optional, `OFF` by default).

```mermaid
flowchart TD
    CLI["CLI (src/cli/helix_cli.c)"] --> Q3["Qwen3 Runtime (src/gguf/qwen3.c)"]
    PY["Python ctypes (python/bdna/)"] --> LEGACY["Legacy Model & Graph API (src/model/, src/graph/)"]
    Q3 --> GGUF["GGUF v2/v3 Frontend (src/gguf/gguf.c)"]
    Q3 --> TOK["Tokenizer (src/gguf/qwen3_tokenizer.c + PCRE2)"]
    Q3 --> QUANT["Quant Dispatch (src/gguf/qwen_quant*.c)"]
    QUANT --> SC["Scalar Reference"]
    QUANT --> A2["AVX2+FMA (isolated TU)"]
    QUANT --> VNNI["AVX-512F/BW/VL/VNNI + p16 Repack (isolated TUs)"]
    Q3 --> KV["Dynamic Layer-Major KV-Cache (F16/F32)"]
    Q3 --> ATTN["Attention (standard / TILE=64 online softmax)"]
    Q3 --> POOL["Persistent pthread Pool (Dekker wakeup)"]
    CLI --> SPEC["Adaptive Lossless N-Gram Speculative Verifier"]
```

## Subsystems Verified Today
1. **GGUF & Multi-Model Config (`src/gguf/gguf.c`, `src/gguf/qwen3.c`):** Strict mmap parser, `qwen3_arch_spec_t` registry (`qwen3` verified; `qwen2` structural metadata only, QKV `.bias` rejected explicitly), OS `MemAvailable` guard, tied-embedding `output_p16` support.
2. **Quantization & SIMD (`src/gguf/qwen_quant*.c`, `src/simd/detect.c`):** `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`; runtime CPUID+XCR0 dispatch; 16-row cacheline-aligned `p16` panels without redundant software prefetch.
3. **Memory & KV-Cache:** Dynamic doubling (`256 → 512 → 1024 → ... → ctx_max`), streamed 32-panel repacking with `madvise(MADV_DONTNEED)`, `--no-repack` mmap fallback.
4. **Inference & Decoding:** Parallel head attention, `standard` and `TILE=64` `online` softmax, greedy/temp/top-k/top-p sampling, optional adaptive n-gram speculative decoding (exponential cooldown backoff).
5. **Legacy BDNA Core (`src/core/`, `src/graph/`, `src/model/`, `src/ops/`, `src/nn/`):** Preserved intact for `TinyStories`, `SmolLM-135M`, tensor/graph APIs, Python `ctypes`, and classic ML/CV helpers.

## Target Evolution (M1–M7)
M1 introduces a clean opaque-handle C17 runtime ABI (`include/helix/*.h`) wrapping the existing verified engine without rewriting working kernels. M2 adds continuous batching & paged/isolated KV cache; M3 adds an independent `server/` OpenAI-compatible HTTP/SSE server; M4 expands Intel/AMD/ARM dispatch & testing; M5 adds an optional `control-center/` UI; M6 adds Docker/systemd/Kubernetes/offline deployments; M7 adds Prometheus metrics, structured logging, and soak testing.
