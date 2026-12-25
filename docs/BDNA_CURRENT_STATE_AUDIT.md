# BDNA current-state audit

**Audit date:** 2026-12-01
**Evidence basis:** inspected repository sources and documentation, retained
Phase 4 measurements, and the fresh `/var/tmp/bdna-next-build` output supplied
for this audit.
**Scope:** the audit records verified implementation, not aspirational header
comments or names of experimental APIs.

## Executive summary

BDNA is a C17 runtime and utility library with two narrow, reference-tested
pretrained-model paths: TinyStories byte-GPT and one pinned SmolLM-135M
Llama-family checkpoint. The SmolLM path supports F32 and an opt-in row-wise
weight-only Q8 representation. It is not a general model-serving runtime:
prefill is serial, each model handle owns mutable KV state, and no production
server, concurrent request scheduler, or tested accelerator backend is
established.

The user-provided fresh Release configure/build passed **16/16 sequential
CTests in 52.08 seconds**, but it used `NDEBUG`, which disabled `assert()`
checks in several C tests. CMake now adds `-UNDEBUG` to GNU/Clang test
executables. A separate fresh single-job Release validation build with those
assertions active passed **16/16 tests in 43.98 seconds** under GNU 16.2.0,
including the initial Stage B state-ownership refactor. The original user
build result remains useful as a pre-fix baseline. After the CMake and state
changes, the user's Fedora GCC 15.3.1 build also passed **16/16** in **44.55
seconds**.

A fresh three-sample F32/Q8 benchmark was subsequently captured from the new
build. It is stored at
[`smollm_f32_q8_gcc1531_baseline.json`](../benchmarks/results/phase4/smollm_f32_q8_gcc1531_baseline.json).
Load-time spread was high and the host had low available memory. Preserve
sample ranges and do not infer a kernel-only improvement or compare directly
to the older Phase 4 run.

## Status vocabulary

- **Implemented and tested:** code exists and a named test or runtime check
  exercises it.
- **Implemented, limited evidence:** code exists, but verification covers
  only a specific model, platform, shape, or workload.
- **Experimental:** partial/demo functionality or insufficient correctness
  evidence for a support claim.
- **Not established:** no integrated implementation and validation evidence
  was found.

## Feature inventory

| Area | Current status | Evidence and boundary |
|---|---|---|
| Native API and build | Implemented | C17 CMake library with static/shared targets, pthreads, mandatory PCRE2 8-bit development files, and optional OpenMP. See [CMakeLists.txt](../CMakeLists.txt) and public headers under [include/](../include/). |
| Tensor and memory | Partial | F32-oriented tensor operations, graph helpers, allocators, and generic mmap helpers exist. Complete dtype semantics, arbitrary stride behavior, and allocation-failure coverage are not established. Model weights are not mmap-backed. |
| CPU SIMD | Implemented, platform-limited | Scalar and common AVX2/NEON paths exist. The global `-march=native` flag was removed; AVX2/FMA is isolated to selected translation units. x86 AVX/AVX-512 checks include OS state. Model F32/Q8 GEMV has guarded AVX2/AVX-512 paths; Q8 row quantization has an AVX-512 path. Non-AVX hardware execution was not available for end-to-end testing. |
| Model configuration/loading | Implemented, narrow | Strict configuration checks and a bounded Safetensors subset are used for known adapters. Exact TinyStories and SmolLM checkpoint paths are validated; general Hugging Face architecture mapping, sharded loading, GGUF, and mmap-backed weights are not established. |
| Transformer execution | Implemented, checkpoint-specific | TinyStories byte-GPT and the exact pinned SmolLM-135M checkpoint have reference tests. No support claim extends to arbitrary GPT-2 or Llama-family checkpoints. |
| Quantization | Implemented, limited evidence | Opt-in row-wise symmetric Q8 and BDQ8 v1 are implemented for the SmolLM Llama adapter. Norms, activations, and KV cache remain F32. Q8 evidence is not general model compatibility; INT4 model loading/execution is not implemented. |
| Prefill/decode/KV | Implemented, single-context | Prefill invokes a one-token path repeatedly. Decode mutates one model-owned cache. There is no verified batched prefill, independent request context, cache sharing, or concurrent use of one model. |
| Tokenization | Implemented, model-specific | TinyStories uses identity UTF-8 bytes; the pinned SmolLM tokenizer JSON path implements its tested ByteLevel BPE configuration. The separate generic tokenizer source is a hard-coded demonstration, not a general tokenizer engine. |
| Sampling | Partial | Greedy and temperature/top-k/top-p paths exist. Reference comparison is strongest for greedy output; different RNG streams are not expected to match other runtimes. |
| Graph and general ML | Experimental/partial | Graph IR, tensor operations, CV/ML utilities, and model-independent helpers exist with varying test depth. Their presence does not establish a general transformer graph compiler or model execution path. |
| Python API | Implemented, limited | `ctypes` wrappers expose model/tokenizer operations and now have context-manager cleanup and closed-handle checks. ABI layout synchronization is manual; no stable version-negotiated C ABI is established. |
| Serving/deployment | Not established | No production CLI, REST API, streaming contract, cancellation, queue/backpressure, request isolation, or continuous batching was verified. |
| Accelerator backend | Not established | CMake options or header declarations do not demonstrate an integrated, tested CUDA, Vulkan, Metal, or other accelerator execution path. |

## Architecture and duplicated surfaces

The active pretrained-model path is concentrated in
[`src/model/model.c`](../src/model/model.c) behind
[`include/bdna_model.h`](../include/bdna_model.h). It combines configuration
handling, checkpoint parsing/mapping, model-specific inference, quantized
weight handling, and tokenizer logic. Mutable cache/scratch/logits/RNG fields
are now grouped in a private `bdna_model_state_t`; that state is still embedded
one-per-model, so this is not yet independent per-request context ownership.
The general tensor/graph API is a separate surface rather than a common
execution engine used by the tested models.

Notable overlap and fragmentation:

- The standalone [`src/nlp/tokenizer.c`](../src/nlp/tokenizer.c) is a
  hard-coded mock, while the verified model tokenizers are separate
  model-specific code in `model.c`.
- Model-local GEMV/Q8 kernels coexist with common BLAS/SIMD kernels. The
  separate implementations have different dispatch and benchmark coverage.
- BDM1, Safetensors F32, and BDQ8 paths exist without one general
  format/architecture registry that owns conversion, validation, and support
  negotiation.
- `src/cv/image.c` appears twice in the CMake source list; the compiler output
  builds one object, so this is a build-description duplication rather than
  evidence of two runtime implementations.

These are consolidation opportunities, not a reason to perform a broad
rewrite. A shared abstraction should be introduced only when it removes
duplicated behavior and can be tested against the existing reference paths.

## Memory and performance bottlenecks

- **Serial prefill:** each prompt token runs the one-token forward path. This
  repeats matrix-vector work where a causal batched path could potentially use
  matrix-matrix kernels. It is the leading measured optimization candidate.
- **Model GEMV:** earlier Callgrind profiling attributed 47.3% of simulated
  inference instructions to model-local `gemv`; this is instruction count,
  not a measured native wall-time percentage.
- **Weight copies:** direct Safetensors reading avoids a checkpoint-sized
  intermediate BDM1 file but still copies F32 weights into model-owned
  allocations. No mapped-weight ownership path is tested.
- **KV cache:** the SmolLM 2,048-position F32 KV allocation is 94,371,840
  bytes. Q8 quantizes weights only; it retains the F32 KV cache.
- **Memory limits:** loader accounting covers model-owned weights/cache/
  scratch, not total process RSS or every tokenizer/loader/runtime allocation.
  Lazy page commitment also makes short-prompt RSS differ from full-context
  RSS.
- **Threading:** a general thread API exists, but model inference has no
  configurable thread count or tested scaling policy.

Historical Phase 4 measurements (four prompt tokens, four decode steps,
one-thread independent processes; the earlier compiler/build):

| Precision | Load median | Prefill median | Decode median | Prompt-process peak RSS |
|---|---:|---:|---:|---:|
| F32 | 285.510 ms | 120.040 ms | 122.679 ms | 530,608 KiB |
| Q8 | 182.188 ms | 43.676 ms | 44.424 ms | 137,288 KiB |

The separate full-context RSS measurements were 627,388 KiB F32 and 233,164
KiB Q8. They are workload-specific and do not establish comparative advantage
against another runtime. Raw data and methods are in the
[Phase 4 benchmark report](./benchmarks/phase4_report.md) and
[`benchmarks/results/phase4/`](../benchmarks/results/phase4/).

Fresh Stage A benchmark from the GCC 15.3.1 build (same pinned checkpoint,
four prompt tokens, four decode steps, one thread, one warm-up and three
samples per precision):

| Precision | Load median (range) | Prefill median (range) | Decode median (range) | Peak RSS median (range) |
|---|---:|---:|---:|---:|
| F32 | 616.984 ms (479.149-722.213) | 111.904 ms (105.420-118.987) | 110.847 ms (109.140-126.649) | 530,144 KiB (529,888-530,492) |
| Q8 | 341.032 ms (183.417-414.200) | 46.547 ms (46.147-56.101) | 43.207 ms (40.702-50.792) | 136,904 KiB (136,576-136,920) |

The JSON reports host `Linux-7.3.4-100.fc43.x86_64` with glibc 2.42 and
eight logical CPUs. Available memory varied from about 1.1 to 1.6 GiB during
the run. Load-time variation is substantial; the Phase 4 data reports a
different glibc/toolchain environment, so cross-run differences are not
attributable to a specific code or compiler change.

## Portability, security, and reliability

- **Portability:** default code is no longer globally compiled with
  `-march=native`; AVX2 code is isolated and runtime-gated. The project still
  uses GCC/Clang-style flags such as `-ffast-math`, and no full runtime test
  was performed on a non-x86 host or a CPU lacking AVX2.
- **Numerics:** `-ffast-math` can change floating-point behavior. Reference
  tests cover exact pinned paths, not all shapes, models, or compiler/ISA
  combinations.
- **Input parsing:** Safetensors/configuration checks cover important bounds,
  duplicates, tensor shapes, and finite F32 values. The parser and
  tokenizer/config surfaces have no reported sustained fuzz campaign or
  allocation-failure injection suite.
- **Concurrency:** mutable model-owned KV/scratch state requires serialized
  access. Python wrappers do not provide request isolation.
- **Deployment/security:** there is no network server in scope to assess for
  authentication, request quotas, or multi-tenant isolation. A future server
  must not be described as secure until those boundaries exist and are tested.
- **API/ABI:** public C struct layouts and Python `ctypes` layouts are manually
  synchronized; ABI version negotiation and compatibility tests are absent.

## Fresh baseline and test coverage

The user-provided fresh build log records:

- CMake configuration/generation succeeded after PCRE2 development files
  became available.
- GCC 15.3.1 and Python 3.14.10 were detected.
- Single-job Release build completed all targets.
- Sequential CTest passed **16/16** in **52.08 seconds**, including
  `llama_smollm_reference`, `llama_smollm_q8_format`, and
  `llama_smollm_q8_quality`.
- Warnings included an unused `beta` parameter in `src/rl/rl_core.c` and
  assertion-only variables in Release test sources.

The original user-provided CTest run used Release `-DNDEBUG`; for example,
[`tests/test_tensor.c`](../tests/test_tensor.c) expresses most checks through
`assert()`, so those checks were compiled out in that run. CMake now adds
`-UNDEBUG` to GNU/Clang test targets, and the separate assertion-enabled
validation build and the subsequent Fedora rebuild passed. The library itself
remains compiled with Release flags; only test executables retain assertions.

The latest CTest run did not configure the optional TinyStories reference
fixture, run sanitizers, fuzz the parsers, or test unavailable CPU/accelerator
hardware. Those remain explicit coverage gaps.

## Highest-priority findings

1. Extend sanitizer coverage for supported configurations; the assertion-
   enabled Release suite now passes.
2. Keep the fresh benchmark's raw samples and environment metadata; do not
   attribute old timing differences to a compiler/kernel change.
3. Profile and implement a batched causal prefill only with per-position
   reference/logit/cache parity.
4. Separate immutable weights from request context before any concurrent
   serving, batching, or prefix-cache work.
5. Expand model/quantization support only with pinned fixtures, licenses,
   independent reference checks, and resource measurements.

See the [implementation inventory](./architecture/IMPLEMENTATION_INVENTORY.md),
[technical debt](./architecture/TECHNICAL_DEBT.md), and
[architecture roadmap](./BDNA_ARCHITECTURE_ROADMAP.md) for status and gates.
