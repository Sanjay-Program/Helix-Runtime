# Implementation Inventory

Baseline audit date: 2026-11-28
Pretrained model verification update: 2026-12-01

Status values: IMPLEMENTED, PARTIALLY_IMPLEMENTED, EXPERIMENTAL, DOCUMENTED_ONLY, NOT_IMPLEMENTED, BROKEN, NEEDS_VERIFICATION.

| Subsystem | Status | Current implementation | Interfaces / files | Tests & benchmarks | Known limitations |
|---|---|---|---|---|---|
| Runtime initialization | PARTIALLY_IMPLEMENTED | Global init/deinit and SIMD detection | `src/core/tensor.c`, `src/simd/detect.c`, `include/bdna.h` | CTest core suites | Thread safety and lifecycle behavior need verification |
| Tensor engine | PARTIALLY_IMPLEMENTED | F32 creation, shapes, strides, views, sparse metadata, transpose/slice primitives | `src/core/tensor.c`, `include/bdna_tensor.h` | `tests/test_tensor.c`, `tests/test_memory.c` | Limited dtype behavior, incomplete shape/overflow validation, legacy workspace lifetime |
| Native model execution | EXPERIMENTAL | BDM1 tiny decoder plus a narrowly validated TinyStories Safetensors F32 adapter; weights, prefill, KV decode, greedy and sampled generation | `src/model/model.c`, `include/bdna_model.h` | `tests/test_model.c`, `tests/test_external_model.c`, pinned-PyTorch parity test | Only one 1.02M-parameter byte-GPT architecture is reference-verified; no general-purpose model support or streaming detokenization |
| Memory engine | PARTIALLY_IMPLEMENTED | Bump arenas, thread-local 16 MiB workspace, mmap helpers, paged KV storage | `src/core/memory.c`, `include/bdna_memory.h` | `tests/test_memory.c`, `benchmarks/bench_memory.c` | Arena growth/alignment and lifetime correctness need stress testing; pinned NUMA tier is not implemented |
| CPU SIMD | PARTIALLY_IMPLEMENTED | Runtime SIMD detection, AVX2/NEON/scalar dispatch and GEMM kernels | `src/simd/*`, `src/ops/blas.c` | `tests/test_gemm.c`, `benchmarks/bench_gemm.c`, benchmark executables | AVX-512/SVE/RVV declarations exist with no corresponding verified kernels |
| Thread pool | EXPERIMENTAL | Parallel range API and platform thread primitives | `src/core/thread.c`, `include/bdna.h` | `tests/test_thread.c` | Work-stealing claim requires verification; API behavior and shutdown lifecycle need stress tests |
| Graph IR | PARTIALLY_IMPLEMENTED | SSA values, node registry, Kahn topological execution, memory planning, autograd functions, graph save/load | `src/graph/graph_ir.c`, `include/bdna.h` | `tests/test_graph.c`, `tests/test_universal.c`, `tests/test_benchmark.c` | Shape inference, graph validation, loader bounds/error checks, and end-to-end backward coverage are incomplete |
| Quantization | EXPERIMENTAL | Q4/Q8/ternary and block-sparse conversion paths | `src/quant/quantize.c`, `src/ops/blas.c`, `src/core/tensor.c` | `tests/test_quant.c`, quantization benchmarks | Formats and packed layouts need independent bit-exact and correctness tests |
| Transformer/attention | EXPERIMENTAL | Graph attention, flash/GQA/MLA and KV helpers declared/partially implemented | `include/bdna.h`, graph and pipeline sources | `tests/bench_*` executables | No verified real-model forward path or end-to-end transformer weight loader |
| Tokenizer | EXPERIMENTAL | Existing longest-match vocabulary plus an identity UTF-8-byte tokenizer for the TinyStories checkpoint | `src/model/model.c`, `include/bdna_model.h`, `src/nlp/tokenizer.c` | `tests/test_external_model.c`, `tests/test_python_external_model.py`, reference parity across English, Tamil, emoji, punctuation, and 255-byte input | Identity bytes are specific to this model; the generic tokenizer is not BPE, SentencePiece, multilingual normalization, or streaming |
| Model formats | EXPERIMENTAL | BDM1 F32 plus a strict external Safetensors F32-to-BDM1 adapter | `src/model/model.c`, `include/bdna_model.h` | Synthetic BDM1 lifecycle, real pretrained checkpoint, malformed-file tests | No GGUF, mmap, sharded models, other tensor dtypes, general Safetensors architecture metadata, or real ONNX weights |
| Training | EXPERIMENTAL | SGD/Adam/AdamW, AMP, LoRA, DPO/KTO/QLoRA-style functions and graph backward paths | `src/nn/optimizer.c`, `src/nn/lora.c`, `src/nn/amp.c`, `src/rl/rl_core.c` | AMP/DDP/Python tests; C training benchmarks | Many APIs are isolated helpers or benchmarks; no complete reproducible training pipeline |
| Computer vision | PARTIALLY_IMPLEMENTED | Image loading/resize/filter/edge/Canny and basic detection/tracking primitives | `src/cv/*`, `src/cv_adv/*` | `tests/test_cv.c`, CV benchmark executables | Real model-backed vision pipelines and robust media decoding are not present |
| Multimodal/speech | EXPERIMENTAL | Spectrogram, CTC and placeholder pipeline interfaces | `src/speech/speech_core.c`, `src/pipeline/pipeline.c` | No dedicated passing integration test | Placeholder preprocessing and no real encoder/decoder model execution |
| Tree/ML | PARTIALLY_IMPLEMENTED | Isolation Forest, GBDT, classic ML, KNN and decomposition helpers | `src/tree/*`, `src/ml/*`, `src/math_adv/*` | `tests/test_tree.c`, `tests/test_scikit.c` | Partial test coverage; API and numerical correctness need broad validation |
| Python API | EXPERIMENTAL | `ctypes` wrappers expose the C model, logits, tokenizer, and generation API; the library path can be set using `BDNA_LIBRARY_PATH` | `python/bdna/__init__.py` | `tests/test_python_external_model.py` loads and generates with the compiled shared library | No async streaming API; Python bindings still rely on manual ABI layout synchronization |
| REST/CLI | NOT_IMPLEMENTED | No REST server or stable model-generation CLI implementation found | `examples/`, root scripts | No tests | Only example programs and Python benchmark scripts exist |
| System-One | NOT_IMPLEMENTED | No typed Choice/Score/Noul provider implementation found | None | None | Provider, mock, schema, retry and accounting APIs are absent |
| Adaptive routing | NOT_IMPLEMENTED | No verified runtime routing controller found | None | None | Dynamic model selection and escalation are absent |
| Verification/reliability | NOT_IMPLEMENTED | Generic graph and file error handling only | Core sources | Unit tests only | No independent JSON/schema/tool/citation verification engine |
| Security | NEEDS_VERIFICATION | The Safetensors subset checks header/offset bounds, duplicate tensor names, element-size overflow, required weight shapes, finite F32 data, configured model memory, and exposes status/diagnostic errors | `src/model/model.c`, `include/bdna_model.h`, `tests/test_safetensors.c` | Malformed/truncated/duplicate files plus ASan/UBSan model-loader tests | No fuzz campaign, allocation-failure injection, exhaustive per-tensor metadata diagnostics, or thread-safety proof |

## Highest-priority baseline findings

1. A fresh CMake build compiles and links. The CMake test suite passed 10/11 baseline tests; the benchmark test depended on its working directory/data fixture.
2. The Makefile build initially failed on this GCC/C17 baseline because TGN used `alloca` without a declared implementation. This was replaced with checked heap allocation, and Make now builds/runs the six core test suites.
3. Ternary tensor packing was not size-safe and warned about an out-of-range `memset` size for an invalid/edge allocation. Validation and `size_t` conversion were added.
4. The existing README and architecture claims are substantially broader than verified implementation behavior. This inventory is the corrected status source.
5. This historical baseline finding motivated the earlier build/portability work. Phase 3 has since verified one narrow external-model path; it does not resolve the broader tensor, graph, or model-compatibility limitations listed here.

## Phase 3 pretrained-model verification

- Verified `holland202/tiny-stories-1m` revision `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; the real 4,078,168-byte F32 Safetensors checkpoint is kept outside the repository.
- Matched the pinned independent PyTorch implementation on five byte-tokenized prompts and 38 prefill/decode logit vectors. Maximum absolute error was `1.716614e-5`; all 38 greedy tokens and all per-vector top five sets agreed.
- The result verifies only this checkpoint, its exact byte-GPT architecture, tokenizer, F32 tensors, and CPU execution. It does not imply general Safetensors, GGUF, Llama, multilingual quality, or quantized inference support.
- See [the execution audit](MODEL_EXECUTION_AUDIT.md), [compatibility matrix](MODEL_COMPATIBILITY.md), and [measured results](../benchmarks/RESULTS.md).
