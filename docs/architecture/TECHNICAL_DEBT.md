# Technical debt and engineering risks

**Reviewed:** 2026-12-01. Priority is based on correctness, portability, and
measured user impact, not on how many APIs or phase labels exist.

| Priority | Debt | Evidence and impact | Required next step |
|---|---|---|---|
| Resolved, GNU-validated | Release test assertions were disabled | [CMakeLists.txt](../../CMakeLists.txt) now adds `-UNDEBUG` to GNU/Clang test executables because several tests use `assert()` (for example [test_tensor.c](../../tests/test_tensor.c)). The updated Fedora GCC 15.3.1 build passed 16/16 CTests in 44.55 seconds; a separate GNU 16.2.0 validation build also passed. | Preserve the target-specific option; validate equivalent behavior if adding a compiler with different undefine-flag syntax. |
| P0 | Prefill is serial token-by-token | [model.c](../../src/model/model.c) calls the single-token forward path for every prompt byte. In the latest one-thread run, BDNA prefill fell from about 3.3k tokens/s at 16 bytes to 2.6k at 255 bytes and lost to the measured PyTorch path on 64–255-byte prompts. | Implement a batched, causal prefill path for one verified architecture, compare logits/cache entries at every position, and measure short/long prompts. |
| P1 | GEMV dominates the sampled inference instruction count | Callgrind on a separate AVX2-compatible profiling build attributed 5,809,536 of 12,281,761 inference instructions (47.3%) to model-local `gemv`. This is simulated instruction count, not native wall-time share. | Keep scalar/reference and optimized kernels separately testable; benchmark multiple shapes and use repeated interleaved measurements before changing dispatch. |
| P1 | Narrow reference-verified model coverage | TinyStories byte-GPT and the exact SmolLM-135M Llama adapter have reference parity; Q8 evidence covers only SmolLM. | Add another exact adapter only with pinned config/tokenizer/weights, independent reference tests, and explicit resource measurements. |
| P1 | Quantized quality coverage is checkpoint-specific | Row-wise Q8 is tested on SmolLM only: 48/53 logit top-1 matches, 7.36% prompt perplexity increase, and 16/16 short greedy decode steps. INT4 is not implemented. | Expand quality evaluation over held-out prompts before broadening Q8; require reference-quality gates before considering INT4 or other models. |
| P1 | No independent inference contexts | Mutable cache, scratch, logits, and RNG are now grouped in private `bdna_model_state_t`, but the state remains embedded one-per-model and is mutated by prefill/decode. The API still requires serialized access to a model instance. | Move the state into allocatable per-request contexts while sharing immutable weights; preserve legacy single-context calls and test two-context isolation, reset, quotas, and thread safety. |
| P1 | Tensor/graph validation and serialization need hardening | The implementation inventory and source audit identify incomplete shape/overflow, graph validation and loader coverage. | Add property/fuzz tests and checked size arithmetic before expanding formats or graph rewrites. |
| P1 | Debug sanitizer suite has known failures | [TESTING.md](../development/TESTING.md) records 12/16 in the historical full Debug/ASan run, including leaks, a GBDT child-index read, and Python/ASan preload integration. The current Release suite passing does not close these issues. | Triage each failure independently, fix root causes, and rerun full ASan/UBSan with Python integration configured correctly. |
| P2 | Threading policy is not demonstrated for inference | A thread API and OpenMP option exist, but no measured native-model scaling policy or request scheduler is established. | Add workload-specific 1/2/4/8-thread tests after kernel parallelism is implemented; avoid spawning per token. |
| P2 | Standalone arena source is not part of the CMake library | `src/core/arena.c` defines `bdna_arena_*`, but the source is absent from `BDNA_CORE_SRC` and the built static library exports none of those symbols. | Determine whether it is obsolete prototype code or an intended allocator; either test/link it explicitly or document its non-use before exposing it. |
| P2 | No verified serving layer | No queueing, batching, streaming, cancellation, backpressure, or request-level memory accounting is implemented. | Keep serving optional and defer until context isolation and single-request behavior are reliable. |
| P2 | Operator-level profiling remains coarse | Phase 3 now records process/model memory by lifecycle stage, but model operator timing and available hardware counters remain absent. | Add opt-in operator profiling only when it can avoid perturbing normal execution; keep raw process/memory metrics separate. |
| Resolved in Phase 4 | Whole-runtime native ISA compilation | The whole library no longer receives `-march=native`; selected AVX2/FMA translation units are isolated, and runtime checks guard model-specific AVX2/AVX-512 paths. | Keep generic code at the compiler baseline; validate scalar/fallback behavior and add a non-AVX2 VM/hardware run when available. |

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
