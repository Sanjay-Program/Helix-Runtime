# Implementation Inventory

Baseline audit date: 2026-11-28
Pretrained model verification update: 2026-12-01

This inventory predates the final Phase 4 CPU/model-kernel changes. The
current consolidated status is in
[BDNA_CURRENT_STATE_AUDIT.md](../BDNA_CURRENT_STATE_AUDIT.md).

Status values: IMPLEMENTED, PARTIALLY_IMPLEMENTED, EXPERIMENTAL, DOCUMENTED_ONLY, NOT_IMPLEMENTED, BROKEN, NEEDS_VERIFICATION.

| Subsystem | Status | Current implementation | Interfaces / files | Tests & benchmarks | Known limitations |
|---|---|---|---|---|---|
| Runtime initialization | PARTIALLY_IMPLEMENTED | Global init/deinit and SIMD detection | `src/core/tensor.c`, `src/simd/detect.c`, `include/bdna.h` | CTest core suites | Thread safety and lifecycle behavior need verification |
| Tensor engine | PARTIALLY_IMPLEMENTED | F32 creation, shapes, strides, views, sparse metadata, transpose/slice primitives | `src/core/tensor.c`, `include/bdna_tensor.h` | `tests/test_tensor.c`, `tests/test_memory.c` | Limited dtype behavior, incomplete shape/overflow validation, legacy workspace lifetime |
| Native model execution | EXPERIMENTAL | BDM1, TinyStories byte-GPT F32, and pinned SmolLM Llama F32 adapters; opt-in row-wise Q8/BDQ8 is limited to SmolLM | `src/model/model.c`, `include/bdna_model.h` | `tests/test_model.c`, `tests/test_external_model.c`, `tests/test_llama_model.c`, pinned reference tests | Only two exact checkpoints have F32 reference evidence; Q8 quality evidence is SmolLM-only; no general model support or serving |
| Memory engine | PARTIALLY_IMPLEMENTED | Allocator/workspace and mmap helpers; each model owns weights, scratch, and an F32 KV cache | `src/core/memory.c`, `include/bdna_memory.h`, `src/model/model.c` | `tests/test_memory.c`, Phase 3/4 memory probes | Model weights are not mmap-backed; no independent request context or process-RSS hard limit; allocator stress remains incomplete |
| CPU SIMD | PARTIALLY_IMPLEMENTED | Runtime scalar/AVX2/NEON dispatch, isolated AVX2/FMA shared kernels, guarded AVX2/AVX-512 model GEMV, and AVX-512 Q8 row quantization | `src/simd/*`, `src/model/model.c` | `tests/test_gemm.c`, SmolLM reference/Q8 tests, Phase 4 benchmark | Full runtime fallback on non-AVX2 hardware and non-x86 execution remain unverified |
| Thread pool | EXPERIMENTAL | Parallel range API and platform thread primitives | `src/core/thread.c`, `include/bdna.h` | `tests/test_thread.c` | Work-stealing claim requires verification; API behavior and shutdown lifecycle need stress tests |
| Graph IR | PARTIALLY_IMPLEMENTED | SSA values, node registry, Kahn topological execution, memory planning, autograd functions, graph save/load | `src/graph/graph_ir.c`, `include/bdna.h` | `tests/test_graph.c`, `tests/test_universal.c`, `tests/test_benchmark.c` | Shape inference, graph validation, loader bounds/error checks, and end-to-end backward coverage are incomplete |
| Quantization | EXPERIMENTAL | Q4/Q8/ternary and block-sparse conversion paths | `src/quant/quantize.c`, `src/ops/blas.c`, `src/core/tensor.c` | `tests/test_quant.c`, quantization benchmarks | Formats and packed layouts need independent bit-exact and correctness tests |
| Transformer/attention | EXPERIMENTAL | Graph attention, flash/GQA/MLA and KV helpers declared/partially implemented | `include/bdna.h`, graph and pipeline sources | `tests/bench_*` executables | No verified real-model forward path or end-to-end transformer weight loader |
| Tokenizer | EXPERIMENTAL | TinyStories identity UTF-8 bytes and a pinned SmolLM Hugging Face ByteLevel BPE path; separate generic tokenizer remains a demonstration | `src/model/model.c`, `include/bdna_model.h`, `src/nlp/tokenizer.c` | `tests/test_external_model.c`, `tests/test_python_external_model.py`, SmolLM tokenizer/reference tests | No general BPE/SentencePiece/tokenizer.json support, streaming, or broad normalization guarantees |
| Model formats | EXPERIMENTAL | BDM1 F32, strict direct Safetensors F32 loading, and opt-in SmolLM row-wise Q8/BDQ8 | `src/model/model.c`, `include/bdna_model.h` | Synthetic BDM1 lifecycle, pinned external checkpoints, malformed-file and Q8 tests | No GGUF, mmap model weights, sharded loading, general tensor types, or arbitrary Safetensors architecture metadata |
| Training | EXPERIMENTAL | SGD/Adam/AdamW, AMP, LoRA, DPO/KTO/QLoRA-style functions and graph backward paths | `src/nn/optimizer.c`, `src/nn/lora.c`, `src/nn/amp.c`, `src/rl/rl_core.c` | AMP/DDP/Python tests; C training benchmarks | Many APIs are isolated helpers or benchmarks; no complete reproducible training pipeline |
| Computer vision | PARTIALLY_IMPLEMENTED | Image loading/resize/filter/edge/Canny and basic detection/tracking primitives | `src/cv/*`, `src/cv_adv/*` | `tests/test_cv.c`, CV benchmark executables | Real model-backed vision pipelines and robust media decoding are not present |
| Multimodal/speech | EXPERIMENTAL | Spectrogram, CTC and placeholder pipeline interfaces | `src/speech/speech_core.c`, `src/pipeline/pipeline.c` | No dedicated passing integration test | Placeholder preprocessing and no real encoder/decoder model execution |
| Tree/ML | PARTIALLY_IMPLEMENTED | Isolation Forest, GBDT, classic ML, KNN and decomposition helpers | `src/tree/*`, `src/ml/*`, `src/math_adv/*` | `tests/test_tree.c`, `tests/test_scikit.c` | Partial test coverage; API and numerical correctness need broad validation |
| Python API | EXPERIMENTAL | `ctypes` wrappers expose model/tokenizer operations and support context-manager cleanup and closed-handle errors | `python/bdna/__init__.py` | `tests/test_python_external_model.py` | No async streaming API or C ABI version negotiation; Python struct layouts remain manually synchronized |
| REST/CLI | NOT_IMPLEMENTED | No REST server or stable model-generation CLI implementation found | `examples/`, root scripts | No tests | Only example programs and Python benchmark scripts exist |
| System-One | NOT_IMPLEMENTED | No typed Choice/Score/Noul provider implementation found | None | None | Provider, mock, schema, retry and accounting APIs are absent |
| Adaptive routing | NOT_IMPLEMENTED | No verified runtime routing controller found | None | None | Dynamic model selection and escalation are absent |
| Verification/reliability | NOT_IMPLEMENTED | Generic graph and file error handling only | Core sources | Unit tests only | No independent JSON/schema/tool/citation verification engine |
| Security | NEEDS_VERIFICATION | The Safetensors/config subset checks header/offset bounds, duplicate fields/tensors, size arithmetic, required shapes, finite F32 data, and configured model-owned memory | `src/model/model.c`, `include/bdna_model.h`, `tests/test_safetensors.c` | Malformed-input tests; targeted sanitizer history | No fuzz campaign, allocation-failure injection, complete process-RSS limit, server boundary, or thread-safety proof |

## Highest-priority baseline findings

1. A fresh CMake build compiles and links. The CMake test suite passed 10/11 baseline tests; the benchmark test depended on its working directory/data fixture.
2. The Makefile build initially failed on this GCC/C17 baseline because TGN used `alloca` without a declared implementation. This was replaced with checked heap allocation, and Make now builds/runs the six core test suites.
3. Ternary tensor packing was not size-safe and warned about an out-of-range `memset` size for an invalid/edge allocation. Validation and `size_t` conversion were added.
4. The existing README and architecture claims are substantially broader than verified implementation behavior. This inventory is the corrected status source.
5. This historical baseline finding motivated the earlier build/portability work. Phase 3 has since verified one narrow external-model path; it does not resolve the broader tensor, graph, or model-compatibility limitations listed here.

## Phase 3 pretrained-model verification

- Verified `holland202/tiny-stories-1m` revision `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; the real 4,078,168-byte F32 Safetensors checkpoint is kept outside the repository.
- Matched the pinned independent PyTorch implementation on five byte-tokenized prompts and 38 prefill/decode logit vectors. Maximum absolute error was `1.716614e-5`; all 38 greedy tokens and all per-vector top five sets agreed.
- The result verifies only this checkpoint, its exact byte-GPT architecture, tokenizer, F32 tensors, and CPU execution. It does not imply general Safetensors, GGUF, Llama, multilingual quality, or quantized inference for TinyStories; Q8 evidence is separate and limited to the pinned SmolLM checkpoint.
- See [the execution audit](MODEL_EXECUTION_AUDIT.md), [compatibility matrix](MODEL_COMPATIBILITY.md), and [measured results](../benchmarks/RESULTS.md).
