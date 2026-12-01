# Current architecture audit

**Verified:** 2026-12-01

**Repository revision:** `63eac5105329d9936bb3c4b8fdea204ac0deb50a`

This audit describes code that exists and was inspected, not the broader claims
or phase labels in older source comments. The runtime is a C17 library with a
narrow, reference-validated pretrained-model path; it is not yet a general LLM
engine.

## Current execution architecture

| Area | Implemented behavior | Evidence and limits |
|---|---|---|
| Public native API | C headers expose tensor, graph, memory, and model operations. | [bdna.h](../../include/bdna.h), [bdna_tensor.h](../../include/bdna_tensor.h), [bdna_model.h](../../include/bdna_model.h). There is no stable C++ runtime layer. |
| Build and dependencies | C17, CMake, pthreads; OpenMP is optional. Python bindings are a separate `ctypes` layer. | [CMakeLists.txt](../../CMakeLists.txt), [BUILDING.md](../development/BUILDING.md). The normal build globally uses `-march=native`, so its portability is not established. |
| Tensor and memory | F32-oriented tensor construction, views, sparse metadata, aligned allocations, a block allocator, and mmap helpers exist. | [tensor.c](../../src/core/tensor.c), [memory.c](../../src/core/memory.c). A separate [arena.c](../../src/core/arena.c) implementation is not listed in the CMake target and its symbols are absent from the built library. This does not imply complete dtype, stride, lifetime, or overflow coverage. |
| CPU kernels | Scalar and AVX2/NEON kernels are present behind runtime dispatch. | [detect.c](../../src/simd/detect.c), [simd_dispatch.c](../../src/simd/simd_dispatch.c), [simd_avx2.c](../../src/simd/simd_avx2.c), [simd_neon.c](../../src/simd/simd_neon.c). AVX-512/SVE/RVV declarations are not evidence of verified kernels. |
| Model loading | BDM1 F32 plus a strict Safetensors adapter for one fixed TinyStories checkpoint. The adapter checks its expected tensor names/shapes and converts through a temporary BDM1 file. | [model.c](../../src/model/model.c), [MODEL_EXECUTION_AUDIT.md](./MODEL_EXECUTION_AUDIT.md). No general Safetensors architecture mapper, GGUF, sharded load, or mmap-backed weight path is established. |
| Transformer execution | Byte-tokenized TinyStories GPT-2-style blocks and a partially implemented generic Llama-like path are in the source. Only the exact TinyStories adapter has independent reference parity. | `logits_forward`, `bdna_model_prefill`, and `bdna_model_decode` in [model.c](../../src/model/model.c). Other architecture code must not be advertised as supported without a real checkpoint parity test. |
| Prefill and decode | Prefill calls the one-token forward path in a loop; decode mutates the model-owned KV cache. | [bdna_model.h](../../include/bdna_model.h), [model.c](../../src/model/model.c). There is no batched prefill API or independently validated multi-request cache. |
| Generation and tokenizer | Greedy and temperature/top-k/top-p paths exist; the verified TinyStories tokenizer maps UTF-8 bytes directly to IDs. | [model.c](../../src/model/model.c), [MODEL_EXECUTION_AUDIT.md](./MODEL_EXECUTION_AUDIT.md). This is not a general BPE or SentencePiece tokenizer stack. |
| Graph and quantization | A graph IR, graph serialization, and tensor/model quantization APIs exist. | [graph_ir.c](../../src/graph/graph_ir.c), [quantize.c](../../src/quant/quantize.c). Their presence does not establish transformer graph execution, safe serialization for arbitrary input, or quantized LLM inference. |
| Serving and integrations | Python `ctypes` wrappers and examples exist. | [python/bdna](../../python/bdna), [examples](../../examples). No production CLI, REST server, streaming API, continuous batching, or cancellation implementation was verified. |

## Verified model capability

The only externally pretrained architecture verified end-to-end is
`tinystories-byte-gpt-v1`: 1,018,624 F32 parameters, five layers, width 128,
four heads, MLP width 512, tied embeddings, 256-byte context, and identity
byte tokenization. The exact checkpoint and reference test are recorded in
[the execution audit](./MODEL_EXECUTION_AUDIT.md).

The CTest reference gate compares 38 logit vectors / 9,728 values. Its measured
maximum absolute error is `1.7166138e-5`; all 38 top-1 and greedy-token results
agree. This validates that checkpoint and path only.

## Baseline verification performed for this audit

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

## Capability labels

- **Reference-verified:** exact TinyStories F32 checkpoint, tokenizer,
  prefill, KV decode, and greedy outputs described above.
- **Tested, not broadly verified:** tensor, graph, thread, CV, quantization,
  and classic-ML unit-test surfaces.
- **Experimental / partial:** generic model/configuration code, quantization
  helpers, graph execution and assorted transformer operators.
- **Unsupported / not established:** general model compatibility, GGUF,
  general-purpose tokenizer support, quantized pretrained LLM execution,
  batched/concurrent serving, and a production server.

The prior implementation inventory remains useful as a module-by-module
catalog; this document supersedes its earlier baseline measurements where the
date or run differs.
