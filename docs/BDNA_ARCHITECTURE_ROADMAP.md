# BDNA architecture roadmap

**Updated:** 2026-12-01
**Planning rule:** each stage is a gated, independently testable increment.
Do not treat a target architecture, header declaration, or successful compile
as an implemented feature.

## Direction

Keep the native C runtime as the small, portable correctness core. Establish
clear ownership and contracts before adding broad model registries,
concurrency, or accelerators. Use reference implementations and benchmark
artifacts to justify every optimization. Keep optional backends optional so a
scalar CPU build remains useful on a low-resource machine.

## Target architecture

```text
BDNA platform
|-- Model management
|   |-- model metadata/registry
|   |-- bounded config and checkpoint validation
|   |-- weight loading/conversion
|-- Model architecture adapters
|   |-- architecture/config mapping
|   |-- tensor/weight mapping
|   |-- tokenizer interface
|-- Execution engine
|   |-- scalar operator references
|   |-- graph/operator execution
|   |-- kernel dispatch and scheduling
|-- Native compute
|   |-- scalar CPU
|   |-- runtime-gated SIMD CPU
|   |-- measured multithreaded CPU
|   |-- optional, hardware-validated backends
|-- Memory
|   |-- immutable model weights
|   |-- per-request context and KV cache
|   |-- quotas, accounting, and allocator policy
|-- Serving/API (later)
    |-- stable C ABI and Python binding
    |-- streaming, cancellation, request queue
```

Only the existing model-specific loader/execution paths, partial graph/tensor
surfaces, CPU kernels, and model-owned cache are currently implemented. This
diagram is a target, not a support statement.

## Prioritization

Priority combines correctness/user impact, feasibility on the current laptop,
and strategic value. Do not chase an aspirational timing or memory number at
the expense of parity, portability, or repeatability.

| Priority | Work | Expected impact | Feasibility | Gate |
|---|---|---|---|---|
| P0 | Keep Release test assertions active; add sanitizer/fuzz gates for bounded parsers | Correctness confidence | High/medium | Assertions demonstrably execute; existing reference tests and sanitizer runs pass. |
| P0 | Maintain a fresh four-token/four-step F32/Q8 baseline for each toolchain | Reproducible performance evidence | High | Raw results include hardware, compiler, flags, model hash, variance, and command. |
| P1 | Profile and implement causal batched prefill for the exact SmolLM adapter | Potentially high prompt-latency improvement | Medium | Per-position logits and KV state match reference; short and long prompts measured without decode regression. |
| P1 | Separate immutable model weights from per-request context | Enables safe multiple requests, quotas, and later serving | Medium/high | Independent contexts do not leak state; reset, errors, memory limits, and thread tests pass. |
| P1 | Expand Q8 quality/perplexity and resource measurements; evaluate reduced-precision KV separately | Lower memory and possible latency | Medium | Held-out prompts, explicit quality threshold, memory delta, and exact format round-trip. |
| P2 | Add a second model architecture using pinned local assets and an independent reference | Compatibility breadth | Medium/high; fixture-dependent | Two distinct architectures pass tokenizer, prefill, decode, and memory tests. |
| P2 | Evaluate weight mmap/streaming and loading peaks | Lower startup/peak memory | Medium; ownership-sensitive | Correct lifetime semantics, page/RSS measurements, and error cleanup under tests. |
| P3 | Stable C ABI, Python ABI checks, then a small CLI/streaming API | Developer experience | Medium | Version/ownership contracts and lifecycle tests land before server features. |
| P3 | Optional backend experiment (oneDNN, XNNPACK, OpenVINO, ONNX EP) | Hardware-specific acceleration/interoperability | Medium/high | Real host/hardware, operator coverage, end-to-end gain, build-size and dependency review. |
| P4 | Request scheduling, bounded queues, cancellation, prefix cache, continuous batching | Production throughput and isolation | High | Only after contexts; concurrency, load, cancellation, p50/p95/p99 and memory-under-load pass. |
| P4 | GPU backend | Potential accelerator throughput | High; hardware unavailable locally | Real device executes; CPU/accelerator numerical validation and transfer-inclusive results. |

## Stage gates

### Stage A - Audit and baseline

**Current state:** fresh Release configure/build and **16/16 sequential CTests**
passed in the user-provided log. A three-sample F32/Q8 timing run from the
GCC 15.3.1 build is recorded in
[`smollm_f32_q8_gcc1531_baseline.json`](../benchmarks/results/phase4/smollm_f32_q8_gcc1531_baseline.json).
That original test run had Release assertions disabled. CMake now adds
`-UNDEBUG` to GNU/Clang test targets; a separate fresh assertion-enabled
Release validation build passed 16/16 CTests under GNU 16.2.0. The updated
Fedora GCC 15.3.1 build also passed 16/16 in 44.55 seconds. Older Phase 4
numbers are not a controlled comparison because the toolchain/runtime
environment differs.

**Gate:** audit/research/roadmap and reproducibility instructions exist;
benchmark run is recorded with toolchain metadata; assertion-enabled tests
pass; known limitations are explicit.

**Status:** PASS for the available build/test and benchmark evidence. Sanitizer
and cross-platform coverage remain subsequent work, not conditions silently
assumed to have passed.

### Stage B - Core architecture

- **Initial step implemented:** mutable cache, scratch, logits, and RNG fields
  are grouped in private `bdna_model_state_t` in `src/model/model.c`. Public
  APIs and behavior are unchanged; state is still one-per-model and is not
  independently shareable.
- Extract stable model metadata/config and tokenizer interfaces only where
  they remove current duplication.
- Separate immutable weights from request-owned context and KV/scratch state.
- Preserve the existing tested model adapters and scalar reference behavior.
- Validate ownership, error cleanup, reset, and independent-context parity.

**Gate:** existing SmolLM F32/Q8 reference tests pass unchanged; two contexts
can run sequentially without state leakage; no registry/plugin abstraction is
added without a real consumer.

The initial grouping step built and passed all 16 CTests, including SmolLM
F32 reference and Q8 format/quality checks, in a GNU 16.2.0 Release validation
tree with test assertions active; the user's Fedora GCC 15.3.1 rebuild also
passed all 16. The full Stage B gate remains open until independent context
ownership and tests are implemented.

### Stage C - CPU performance

- Add operator timing for load, prompt prefill, cached decode, GEMV/GEMM, and
  attention without changing the normal inference path.
- Profile short and long prompts before optimizing.
- Implement one causal batched-prefill or kernel change at a time; compare
  scalar/reference output at every prompt position and cached step.
- Evaluate thread counts only after single-thread kernels and ownership are
  reliable.

**Gate:** repeated/interleaved benchmark results show improvement for the
target workload; include absolute and percentage delta, min/median/max or
variance, build/hardware, memory, and model quality. Do not generalize a
single-host result.

### Stage D - Quantization and memory

- Complete held-out Q8 quality/perplexity measurements.
- Research INT4 and reduced-precision KV, but implement only after explicit
  format, quality, and memory budgets are set.
- Evaluate mmap/streamed loading and allocation plans with process RSS and
  ownership tests.

**Gate:** format round-trip, reference quality limits, full-context memory,
load peak, and cleanup tests pass. F32 remains the correctness reference.

### Stage E - Model compatibility

- Add a second architecture only when pinned weights, configuration,
  tokenizer, independent reference, and license are available.
- Generalize tokenization/config handling based on those real adapters.
- Consider sharded formats only with bounded-memory parsing and tests.

**Gate:** at least two distinct architectures pass reference-tested
tokenization, prefill, decode, and memory accounting. Do not infer support from
similar model names or tensor shapes.

### Stage F - Serving and concurrency

- Stabilize/version the C API and validate Python ABI ownership.
- Add streaming/cancellation and request scheduling only after context
  isolation.
- Keep queues, tokens, contexts, and model loading bounded.

**Gate:** concurrent request isolation, cancellation, failure cleanup,
backpressure, and p50/p95/p99 latency/memory-under-load tests pass.

### Stage G - Hardware backends

- Define a backend boundary around operations that have stable semantics.
- Prototype one optional backend only with actual hardware.
- Measure transfers, fallback behavior, build/deployment size, and numerical
  error.

**Gate:** CPU-only remains supported; a real target device passes parity and
end-to-end performance validation.

### Stage H - Security and productization

- Add parser fuzzing, sanitizer coverage, allocation-failure injection, API
  security review, package/SBOM/license review, and deployment documentation.
- Publish model/format support matrices and reproducible benchmark instructions.
- Remove claims that are not backed by tests on supported hardware.

**Gate:** release checklist, known-issue list, security boundaries, packaging,
and all platform/model claims are evidence-backed.

## Resource and risk constraints

The active target machine is a Fedora laptop with an Intel Core i3-1125G4,
four physical cores/eight logical CPUs, integrated graphics, and about 8 GiB
RAM. The observed environment had about 1.4 GiB available memory, swap in
use, and about 25 GiB free under `/var/tmp`. Keep builds single-job, tests and
model runs sequential, and never run large reference models concurrently.
There is no NVIDIA GPU evidence. Cross-platform or accelerator claims require
external CI or real supported hardware.

Primary risks are false-green Release tests, host-load/compiler-sensitive
timings, mutable context state, narrow model/quantization evidence, parser
attack surface, memory limits that are not process-RSS limits, and dependency
cost if a large backend is adopted too early.

See the [current-state audit](./BDNA_CURRENT_STATE_AUDIT.md) and
[competitive technical research](./BDNA_COMPETITIVE_TECHNICAL_RESEARCH.md).
