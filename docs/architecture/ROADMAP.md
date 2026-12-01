# Evidence-driven runtime roadmap

This is the implementation sequence for the current repository, not a promise
that every target-architecture component will be built. Work should remain
small enough to validate and revert independently.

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

- Remove whole-runtime `-march=native` dependence.
- Establish a portable baseline ISA and isolated target-specific kernels.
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

## Phase 3 — Model boundary and architecture registry

- Separate model metadata/architecture selection from weight-container
  parsing.
- Implement one widely used dense decoder architecture completely, including
  tokenizer and special-token behavior.
- Add a public checkpoint fixture only when its license and storage policy
  permit it; otherwise use a pinned external artifact and checksum.

**Gate:** independent reference logits, greedy tokens, reset/cache lifecycle,
loader failures, and recorded resource limits.

## Phase 4 — Quantized inference

- Select one explicitly specified weight format and implement its metadata,
  unpacking and kernel semantics.
- Compare against F32 for numerical error and task/perplexity quality.

**Gate:** exact format test vectors, accuracy limits, memory and throughput
measurements, and no claim based solely on file size.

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
