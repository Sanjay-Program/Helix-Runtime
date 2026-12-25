# Phase 4 Work Log

## Scope and protection baseline

Phase 4 began on branch `main`, three commits ahead of `origin/main`, with
pre-existing uncommitted changes from the preceding runtime work. The initial
worktree had 12 modified tracked files, no staged changes, and 35 untracked
paths, including Phase 2/3 benchmark data, tests, and executable files. All
were preserved. No commit or push was made.

The requested fresh build directory `/var/tmp/bdna-phase4` did not exist and
was created for this baseline. Host: x86_64 Intel Core i3-1125G4, 8 logical
CPUs, 7.4 GiB RAM, 7.4 GiB swap; GCC 16.2.0 and CMake 4.4.4. The baseline
Release compile uses project-wide `-march=native` and `-ffast-math`.

The Hugging Face snapshot's model symlink was broken, but the content-addressed
model blob was present and matched the pinned SHA-256. The baseline used that
blob directly; config and tokenizer assets were available in the snapshot.

## Stage 0 — Repository audit and baseline reproduction

**Status: PASS.**

- `git status --short --branch`, branch, recent log, tracked file inventory,
  staged/unstaged summaries, and all untracked files were recorded before
  editing.
- A fresh Release build completed with
  `cmake --build /var/tmp/bdna-phase4 --parallel 1`.
- Baseline CTest: **16/16 passed**, sequentially. This included SmolLM F32
  reference parity, Q8 format/budget and Q8 quality checks.
- Build warnings in unrelated existing code include the unused `beta`
  parameter in `src/rl/rl_core.c`; assertion-only test variables also warn in
  Release because `NDEBUG` is set.
- The Stage 0 gap analysis is captured in
  [`phase4_architecture.md`](../architecture/phase4_architecture.md) and the
  capability-specific documents in `docs/architecture/`.

## Stage 1 — Runtime configuration and model boundary

**Status: PARTIAL, focused configuration milestone implemented.**

- JSON configuration parsing now walks root-level JSON fields and validates
  their types, duplicate keys, aliases, integer bounds, trailing data, and
  supported Llama feature values.
- Unknown configuration fields and unsupported Llama features are rejected
  instead of being silently treated as defaults.
- Key/value configs reject unknown or duplicate keys and malformed or
  out-of-range numbers.
- `bdna_model_config_validate` rejects unterminated architecture/format fields
  and limits BDQ8 to the Llama adapter.
- Focused malformed-configuration tests were added to the existing
  Safetensors test executable.
- Targeted `model`, Safetensors, SmolLM F32 reference, and Q8 format tests
  passed after the change.
- A general architecture registry and tensor abstraction were not introduced:
  the two checkpoint paths still have distinct architecture-specific tensor
  mapping/execution, and an empty registry would add indirection without
  reducing those assumptions.

## Stage 2 — Portable CPU kernels

**Status: PARTIAL, portable dispatch and model GEMV milestone implemented.**

- Removed global native-ISA tuning. AVX2/FMA kernels are compiled in isolated
  source files; generic code remains at the compiler baseline target.
- The x86 detector now requires OSXSAVE, AVX, and XCR0 YMM state before
  exposing AVX features; AVX-512 additionally requires XCR0 mask/ZMM state.
  AMX is not reported without checking its OS permission.
- The generated elementwise kernel source and generator provide scalar
  implementations when AVX2 is unavailable at compile time.
- Added runtime-gated AVX-512 and AVX2 F32 and Q8 model GEMV paths and an
  AVX-512 Q8 row quantizer; other cases retain scalar execution. The pinned
  reference and Q8 quality checks pass.
- Built with one job, verified runtime dispatch selected AVX2, compiled the
  generated-kernel fallback without AVX flags, and reran all **16/16 CTests**.
  Full runtime fallback testing on a non-AVX2 machine remains unavailable.
- A three-run F32/Q8 SmolLM benchmark is stored at
  `benchmarks/results/phase4/smollm_f32_q8_model_kernels.json`. Its Q8
  medians improved relative to Phase 3; F32 is mixed. These are end-to-end
  observations, not an isolated kernel comparison.

## Remaining stages

## Stage 3 — Quantization

**Status: PARTIAL, existing Q8 format retained and model GEMV accelerated.**

- BDQ8 v1, row-wise Q8 quality checks, and F32 defaults are unchanged.
- Runtime-gated AVX-512/AVX2 Q8 GEMV and AVX-512 row quantization passed the
  pinned Q8 format and quality tests.
- No INT4 format or broad quality campaign was added. The generic-build
  benchmark improved on Q8 timing in this host run, but does not isolate the
  kernel changes from prior build/compiler flags.

## Stage 4 — Memory and KV cache

**Status: PARTIAL, context-capacity sweep and full-context profile reproduced.**

- Re-ran the existing 2,048-token full-context probe for F32 and Q8 under
  `benchmarks/results/phase4/` after final kernel changes. Full-context RSS
  was 627,388/233,164 KiB;
  requested model totals and the 94,371,840-byte F32 KV cache match the prior
  profile closely. Full-context prefill took 100.43/57.02 seconds.
- Measured capacities 128, 512, 1,024, and 2,048 for both precisions. Requested
  KV cache grows linearly from 5,898,240 to 94,371,840 bytes; process RSS at
  model load is nearly flat because untouched zeroed cache pages are lazy.
- mmap, dynamic cache allocation, tokenizer budgeting, and a hard process RSS
  limit remain unimplemented.

## Stage 5 — Tokenizer and model breadth

**Status: PARTIAL, existing pinned tokenizer coverage retained.**

- SmolLM BPE reference fixtures and tokenizer round-trip coverage remain the
  validated boundary. A live Python ctypes smoke check against the pinned model
  also passed model load, tokenizer round trip, reset/logits determinism, and
  generation.
- No second pretrained checkpoint was available locally. General
  tokenizer.json support and new architecture adapters remain out of scope.

## Stage 6 — API and Python reliability

**Status: PARTIAL, Python native-handle lifecycle hardened.**

- `NativeModel` and `NativeTokenizer` now support context-manager cleanup and
  raise explicit errors when operations are attempted after close.
- The optional Python external-model test covers closed-handle behavior.
- No C API version negotiation was added. The existing public model C structs
  and Python `ctypes` layout remain manually synchronized, and each model's
  mutable KV state still requires serialized access.

Memory-budget accounting excludes tokenizer/loader overhead; model inference
has no thread-count control.

Phase 4 measurements belong under `benchmarks/results/phase4/` and must not
replace earlier phase artifacts. Update final status as further work proceeds.
