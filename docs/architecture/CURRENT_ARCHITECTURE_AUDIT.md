# Current architecture audit

**Verified:** 2026-12-01

**Repository revision:** `63eac5105329d9936bb3c4b8fdea204ac0deb50a`

This audit predates the final Phase 4 changes. The current canonical audit,
including the fresh GCC 15.3.1 build/test result, is
[BDNA_CURRENT_STATE_AUDIT.md](../BDNA_CURRENT_STATE_AUDIT.md).

This audit describes code that exists and was inspected, not the broader claims
or phase labels in older source comments. The runtime is a C17 library with a
narrow, reference-validated pretrained-model path; it is not yet a general LLM
engine.

## Current execution architecture

| Area | Implemented behavior | Evidence and limits |
|---|---|---|
| Public native API | C headers expose tensor, graph, memory, and model operations. | [bdna.h](../../include/bdna.h), [bdna_tensor.h](../../include/bdna_tensor.h), [bdna_model.h](../../include/bdna_model.h). There is no stable C++ runtime layer. |
| Build and dependencies | C17, CMake, pthreads; OpenMP is optional. Python bindings are a separate `ctypes` layer. | [CMakeLists.txt](../../CMakeLists.txt), [BUILDING.md](../development/BUILDING.md). Phase 4 removed global `-march=native`; AVX2/FMA flags are isolated to selected translation units. GCC/Clang-style flags and non-x86 runtime validation remain portability limitations. |
| Tensor and memory | F32-oriented tensor construction, views, sparse metadata, aligned allocations, a block allocator, and mmap helpers exist. | [tensor.c](../../src/core/tensor.c), [memory.c](../../src/core/memory.c). A separate [arena.c](../../src/core/arena.c) implementation is not listed in the CMake target and its symbols are absent from the built library. This does not imply complete dtype, stride, lifetime, or overflow coverage. |
| CPU kernels | Scalar and AVX2/NEON kernels are present behind runtime dispatch. Selected model GEMV paths use guarded AVX2/AVX-512 implementations; Q8 row quantization has an AVX-512 implementation. | [detect.c](../../src/simd/detect.c), [simd_dispatch.c](../../src/simd/simd_dispatch.c), [simd_avx2.c](../../src/simd/simd_avx2.c), [simd_neon.c](../../src/simd/simd_neon.c), and [model.c](../../src/model/model.c). End-to-end runtime testing on non-AVX2 hardware and non-x86 hardware remains unavailable. |
| Model loading | BDM1 F32, direct F32 Safetensors loading, and opt-in row-wise Q8 Safetensors/BDQ8 loading for the pinned SmolLM Llama adapter. TinyStories Q8 is not established. | [model.c](../../src/model/model.c), [MODEL_EXECUTION_AUDIT.md](./MODEL_EXECUTION_AUDIT.md). No general Safetensors architecture mapper, GGUF, sharded load, or mmap-backed weight path is established. |
| Transformer execution | Byte-tokenized TinyStories GPT-2-style blocks and the exact pinned SmolLM-135M Llama checkpoint have independent F32 reference parity; the latter also has limited Q8 quality evidence. | `logits_forward`, `bdna_model_prefill`, and `bdna_model_decode` in [model.c](../../src/model/model.c). Do not generalize checkpoint-specific validation to other models. |
| Prefill and decode | Prefill calls the one-token forward path in a loop; decode mutates the model-owned KV cache. | [bdna_model.h](../../include/bdna_model.h), [model.c](../../src/model/model.c). There is no batched prefill API or independently validated multi-request cache. |
| Generation and tokenizer | Greedy and temperature/top-k/top-p paths exist; TinyStories byte tokenization and the pinned SmolLM tokenizer have reference checks. | [model.c](../../src/model/model.c), [MODEL_EXECUTION_AUDIT.md](./MODEL_EXECUTION_AUDIT.md). This is not a general BPE or SentencePiece tokenizer stack. |
| Graph and quantization | A graph IR, graph serialization, and tensor/model quantization APIs exist; a separate opt-in row-wise Q8 inference path is validated for SmolLM only. | [graph_ir.c](../../src/graph/graph_ir.c), [quantize.c](../../src/quant/quantize.c), [PHASE3_QUANTIZATION.md](./PHASE3_QUANTIZATION.md). This does not establish arbitrary quantized transformer execution or general format compatibility. |
| Serving and integrations | Python `ctypes` wrappers and examples exist. | [python/bdna](../../python/bdna), [examples](../../examples). No production CLI, REST server, streaming API, continuous batching, or cancellation implementation was verified. |

## Verified model capability

The externally pretrained architectures verified end-to-end are
`tinystories-byte-gpt-v1` and the exact pinned `HuggingFaceTB/SmolLM-135M`
Llama checkpoint. TinyStories has 1,018,624 F32 parameters, five layers,
width 128, four heads, MLP width 512, tied embeddings, 256-byte context, and
identity byte tokenization. SmolLM's tokenizer and F32 inference have
reference tests; Q8 has a separate limited quality gate. Checkpoint revisions,
checksums, and limitations are recorded in [the execution audit](./MODEL_EXECUTION_AUDIT.md).

The TinyStories CTest reference gate compares 38 logit vectors / 9,728 values.
Its measured maximum absolute error is `1.7166138e-5`; all 38 top-1 and
greedy-token results agree. SmolLM Q8 agrees on 48/53 logit-vector top-1
results, with a 7.36% prompt perplexity increase and 16/16 tested greedy
decode steps matching. These validate only their respective checkpoints and
paths.

## Phase 1 baseline verification performed for this audit

- Separate CMake Release build completed with GCC 16.2.0 and CMake 4.4.4.
- All 16 configured Release CTest entries passed, including malformed
  Safetensors, C/Python API, and pinned PyTorch parity tests.
- Native and PyTorch TinyStories measurements were rerun with the pinned
  checkpoint, one thread, five warmups, ten repetitions, and the same
  synthetic byte prompts. See [baseline status](../benchmarks/BASELINE_STATUS.md)
  and retained raw files under
  [`phase1_cpu_audit_20261201`](../../benchmarks/results/phase1_cpu_audit_20261201/).
- The system had 7.4 GiB visible RAM, about 1.2 GiB available, and 5.1 GiB
  swap in use during the initial run. The later captured machine inventory
  showed 0.87 GiB available and 4.86 GiB swap in use; results are
  host-load-sensitive.

## Phase 3 validation

- Fresh single-job CMake Release build completed under
  `/var/tmp/bdna-phase3-baseline`.
- All 16 configured CTest entries passed, including SmolLM F32 reference
  parity, Q8 format/budget checks, and Q8 reference quality.
- Optional TinyStories external/reference tests were not configured because
  the pinned checkpoint was not present in the cache.

## Phase 4 and fresh Stage A validation

- Phase 4 removed global `-march=native`, isolated AVX2/FMA compilation, added
  OS-aware AVX feature checks, model F32/Q8 GEMV paths, and AVX-512 Q8 row
  quantization. Scalar generated-kernel fallback was separately compiled and
  checked.
- The new `/var/tmp/bdna-next-build` Release build configured and built with
  GCC 15.3.1; the user-provided sequential CTest run passed 16/16 in 52.08
  seconds. Release `-DNDEBUG` disabled `assert()` checks in several test
  sources. CMake now adds `-UNDEBUG` to GNU/Clang test targets; a fresh
  assertion-enabled Release build in a separate validation tree passed
  16/16 in 43.98 seconds under GNU 16.2.0 after the initial Stage B state
  refactor. See the
  [current audit](../BDNA_CURRENT_STATE_AUDIT.md).
- A fresh short F32/Q8 benchmark is recorded in
  [`smollm_f32_q8_gcc1531_baseline.json`](../../benchmarks/results/phase4/smollm_f32_q8_gcc1531_baseline.json).
  Its load-time ranges are wide under low available memory; the older Phase 4
  compiler/runtime environment is not a controlled comparison.

## Capability labels

- **Reference-verified:** exact TinyStories F32 checkpoint and exact SmolLM
  F32 checkpoint/tokenizer; SmolLM Q8 has a separate limited quality gate.
- **Tested, not broadly verified:** tensor, graph, thread, CV, quantization,
  and classic-ML unit-test surfaces.
- **Experimental / partial:** generic model/configuration code, general
  quantization helpers, graph execution and assorted transformer operators.
- **Unsupported / not established:** general model compatibility, GGUF,
  general-purpose tokenizer support, quantized pretrained LLM execution,
  batched/concurrent serving, and a production server.

The prior implementation inventory remains useful as a module-by-module
catalog; this document supersedes its earlier baseline measurements where the
date or run differs.
