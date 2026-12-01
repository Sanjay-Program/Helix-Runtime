# Technical debt and engineering risks

**Reviewed:** 2026-12-01. Priority is based on correctness, portability, and
measured user impact, not on how many APIs or phase labels exist.

| Priority | Debt | Evidence and impact | Required next step |
|---|---|---|---|
| P0 | Global host-specific compiler flags | [CMakeLists.txt](../../CMakeLists.txt) appends `-march=native` to the whole library. Runtime dispatch cannot make code compiled with unsupported instructions portable. | Compile the baseline library for a documented minimum ISA; compile ISA-specific translation units separately and dispatch only after capability checks. Validate on a baseline VM or emulator. |
| P0 | Prefill is serial token-by-token | [model.c](../../src/model/model.c) calls the single-token forward path for every prompt byte. In the latest one-thread run, BDNA prefill fell from about 3.3k tokens/s at 16 bytes to 2.6k at 255 bytes and lost to the measured PyTorch path on 64–255-byte prompts. | Implement a batched, causal prefill path for one verified architecture, compare logits/cache entries at every position, and measure short/long prompts. |
| P1 | GEMV dominates the sampled inference instruction count | Callgrind on a separate AVX2-compatible profiling build attributed 5,809,536 of 12,281,761 inference instructions (47.3%) to model-local `gemv`. This is simulated instruction count, not native wall-time share. | Keep scalar/reference and optimized kernels separately testable; benchmark multiple shapes and use repeated interleaved measurements before changing dispatch. |
| P1 | No broadly validated model architecture | The only external pretrained checkpoint with reference parity is TinyStories byte-GPT. | Implement one common dense architecture completely, including config, weights, tokenizer, RoPE, cache and generation; gate support on reference parity. |
| P1 | Model loading copies data through a temporary format | The validated Safetensors adapter converts the supported subset to BDM1 and performs extra I/O/copies. | Measure load time and peak memory first; then design a validated direct or mmap-backed owned-weight path with explicit lifetime rules. |
| P1 | Context is mutable state on the model object | A model's KV cache and scratch are mutated by prefill/decode; the API documents that callers serialize access. There is no cache isolation across concurrent requests. | Separate immutable weights from request contexts; test reset, multiple contexts, allocation quotas and thread safety. |
| P1 | Quantization helpers are not quantized LLM inference | `bdna_quantize_tensor` and `bdna_quantize_model` exist, but no external quantized checkpoint path or parity/quality study is established. | Specify one format exactly, implement decode and kernels, then validate numerical error, memory, perplexity and speed. |
| P1 | Tensor/graph validation and serialization need hardening | The implementation inventory and source audit identify incomplete shape/overflow, graph validation and loader coverage. | Add property/fuzz tests and checked size arithmetic before expanding formats or graph rewrites. |
| P1 | Debug sanitizer suite has known failures | [TESTING.md](../development/TESTING.md) records 12/16 in the historical full Debug/ASan run, including leaks, a GBDT child-index read, and Python/ASan preload integration. The current Release suite passing does not close these issues. | Triage each failure independently, fix root causes, and rerun full ASan/UBSan with Python integration configured correctly. |
| P2 | Threading policy is not demonstrated for inference | A thread API and OpenMP option exist, but no measured native-model scaling policy or request scheduler is established. | Add workload-specific 1/2/4/8-thread tests after kernel parallelism is implemented; avoid spawning per token. |
| P2 | Standalone arena source is not part of the CMake library | `src/core/arena.c` defines `bdna_arena_*`, but the source is absent from `BDNA_CORE_SRC` and the built static library exports none of those symbols. | Determine whether it is obsolete prototype code or an intended allocator; either test/link it explicitly or document its non-use before exposing it. |
| P2 | No verified serving layer | No queueing, batching, streaming, cancellation, backpressure, or request-level memory accounting is implemented. | Keep serving optional and defer until context isolation and single-request behavior are reliable. |
| P2 | Observability is too coarse | Current benchmarks time whole prefill/decode phases; hardware counters were unavailable and operator timing is absent. | Add opt-in profiling hooks that do not alter normal execution, plus clear metric definitions and raw samples. |

## Experiment decisions

Two GEMV experiments were measured and not retained:

1. Redirecting model GEMV calls to the existing AVX2-dispatched implementation
   regressed prefill in most of the nine paired cases.
2. A portable four-row unroll showed inconsistent pair-to-pair results. Pooled
   median prefill changes ranged from `+0.7%` at 16 bytes to `+11.1%` at 192
   bytes, but one 255-byte decode comparison regressed `5.9%`, and repeated
   pairs changed direction. The shared host and small number of paired batches
   do not establish a stable general win.

Raw samples and the profiling artifact are retained under
[`phase1_cpu_audit_20261201`](../../benchmarks/results/phase1_cpu_audit_20261201/).
Do not treat these experiments as production performance improvements.
