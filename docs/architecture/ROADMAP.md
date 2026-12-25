# Evidence-driven runtime roadmap

This is the implementation sequence for the current repository, not a promise
that every target-architecture component will be built. Work should remain
small enough to validate and revert independently.

The current consolidated, stage-gated roadmap is
[BDNA_ARCHITECTURE_ROADMAP.md](../BDNA_ARCHITECTURE_ROADMAP.md). This earlier
phase plan is retained as historical context; its portability and benchmark
status must not be used instead of the current audit.

## Phase 0 — Verified baseline (current audit complete)

- Build a fresh Release tree with the pinned TinyStories checkpoint and
  reference implementation.
- Run all CTest entries and retain native/PyTorch raw samples.
- Preserve the exact checkpoint parity test as a regression gate.
- Profile inference with explicit limitations; hardware counters are not
  available on the current host.

**Gate:** reproducible build, no unreported test failures, unchanged parity,
and raw results with hardware/software configuration.

## Phase 1 — Portability and safety prerequisites

**Portability flags:** global `-march=native` was removed in Phase 4 and
AVX2/FMA flags were isolated to selected translation units. Runtime validation
on non-AVX2 hardware remains outstanding.

- Maintain a portable baseline ISA and isolated target-specific kernels.
- Make SIMD dispatch testable with both optimized and scalar paths.
- Fix known Debug/ASan failures and broaden malformed-model fuzzing.
- Keep allocation limits and diagnostics explicit.

**Gate:** baseline build runs without ISA-specific hardware; sanitizer and
malformed-input tests pass; public API behavior remains unchanged.

## Phase 2 — CPU kernels and measured prefill

- Add shape-focused GEMV/GEMM tests; retain scalar reference calculations.
- Profile prompt prefill and cached decode separately.
- Implement one kernel change at a time; compare interleaved repetitions on a
  quiet host, across representative dimensions and prompt lengths.
- Evaluate batched causal prefill, which can use matrix-matrix kernels rather
  than repeatedly invoking a single-token path.
- Add thread scaling only after single-thread kernels are reliable.

**Gate:** parity for every prompt position and cached step; measured wins in
the intended workload with no material regressions in short-prompt decode.

## Phase 3 — Memory accounting and weight-only INT8

- Record process snapshots, allocator statistics, model-owned allocation
  categories, tmpfs impact, full-context memory, and unload behavior.
- Remove the full-checkpoint Safetensors-to-BDM1 temporary copy and avoid
  clearing the complete KV cache on logical reset.
- Implement versioned row-wise Q8 for the exact pinned SmolLM adapter, keeping
  F32 as the default and comparing quality, memory, and performance.
- Preserve external model files and record their exact pinned revision and
  checksum.

**Status:** Implemented and reference-tested for the exact SmolLM-135M
checkpoint; not generalized to other model architectures or quantized formats.

**Gate:** per-phase profiles, direct-load ownership, Q8 serialized
round-trip, budget checks, tokenizer/logit/decode quality, and sequential
F32/Q8 benchmarks. See the [memory audit](./PHASE3_MEMORY_AUDIT.md),
[quantization design](./PHASE3_QUANTIZATION.md), and
[measured results](../benchmarks/PHASE3_MEMORY_BASELINE.md).

## Phase 4 — Quantization and architecture expansion

- Broaden model boundaries/configuration only when a second exact reference
  implementation and pinned checkpoint are available.
- Evaluate INT4 feasibility and quality before implementing it; do not infer
  model support from the general tensor quantization helpers.
- Consider separate model metadata/architecture registries and packed-weight
  kernels only after per-format numerical and memory evidence.

**Gate:** exact format tests, accuracy/perplexity limits, reference parity,
memory and throughput measurements, and no support claim based solely on file
size.

## Phase 5 — Multi-context execution and serving

- Split immutable model weights from per-request context/KV state.
- Add cancellation, bounded queues, concurrency quotas and optional streaming.
- Benchmark single request separately from batch/concurrent serving.

**Gate:** lifecycle/thread tests, p50/p95/p99 latency, memory-under-load, and
no state leakage across requests.

## Phase 6 — Optional accelerator backend

- Introduce a backend interface only after CPU semantics and model boundaries
  are stable.
- Implement one backend incrementally; measure transfer and end-to-end costs.

**Gate:** CPU-only remains usable; numerical parity and end-to-end wins are
measured on an available accelerator.

## Phase 7 — Release readiness

- Complete security, fuzzing, API/versioning, packaging, diagnostics and
  reproducible benchmark documentation.
- Remove stale capability claims unless automated tests support them.

See [current audit](./CURRENT_ARCHITECTURE_AUDIT.md), [target architecture](./TARGET_ARCHITECTURE.md),
and [technical debt](./TECHNICAL_DEBT.md). Do not combine independent phases
into an unreviewed rewrite.
