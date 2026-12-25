# Phase 4 Architecture and Gap Analysis

## Current runtime map

```text
Application
  -> public C API (`include/bdna_model.h`)
  -> one model handle containing weights, KV cache, scratch, and position
  -> config validation and architecture-specific dispatch in `model.c`
  -> BDM1 / direct Safetensors / BDQ8 readers
  -> TinyStories byte-GPT or Llama-family execution
  -> runtime-dispatched model GEMV and shared F32 activation/cache code
  -> malloc/calloc-owned buffers

Separate shared-library path:
  -> general tensor/NN API
  -> scalar / AVX2 / NEON dispatch in `src/simd`
```

The C API is the native execution boundary; Python `ctypes` is a wrapper, not
the inference implementation. The model API does not yet separate immutable
weights from per-request context. Each model instance has one mutable cache and
must be externally serialized.

## Stage 0 findings

- The working tree contained prior Phase 2/3 changes and untracked results,
  tests, and executables. They were recorded and preserved.
- Fresh Release build in `/var/tmp/bdna-phase4`, GCC 16.2.0, single job:
  **passed**.
- Baseline CTest: **16/16 passed**, including pinned SmolLM F32 and Q8 tests.
- SmolLM was available through a local content-addressed blob whose cache
  symlink was broken. Its SHA-256 matched the pinned revision.
- The compiler applies `-march=native` to all code. The SIMD library has
  runtime selection, but architecture-specific translation units are not
  separately isolated from generic code.
- The pretrained-model `gemv` and Q8 `weight_gemv` are implemented in
  `src/model/model.c`; they do not call the general dispatched GEMV.
- Q8 and F32 share F32 activations, norms, KV cache, attention, and output
  processing. There is no model inference thread-count setting.
- Direct Safetensors load avoids a second full F32 model but still owns copied
  tensor allocations; there is no mmap-backed model storage.
- The model config parser now rejects unknown root keys and unsupported
  Llama-specific settings. This is intentionally a narrow schema, not a
  general Hugging Face config parser.

## Configuration and architecture boundary

The existing format strings and C struct remain in place. The Stage 1
configuration parser accepts a constrained set of recognized fields, validates
types and integer ranges, detects duplicate fields and conflicting aliases,
and rejects unsupported fields. The verified model types remain the exact
TinyStories byte-GPT adapter and the Llama-style path validated against
SmolLM-135M. No general architecture registry was added because there are
still only two checkpoint-specific execution paths and no reusable
architecture plugin lifecycle to register.

The tensor descriptor remains private to `model.c`. It records name, shape,
rank, F32 or Q8 representation, row scales, data count, and owned heap
buffers. It does not expose a generalized alignment, mapped storage, or
location contract.

## Stage status

| Stage | Status | Evidence / remaining work |
|---|---|---|
| 0. Audit and baseline | Complete | Fresh Release build; 16/16 CTests passed |
| 1. Config/model boundary | Partial | Strict known-field parser and malformed-input tests; no registry or generalized tensor API |
| 2. CPU kernels | Partial | Generic baseline, isolated AVX2 shared kernels, AVX2/AVX-512 model GEMV; OS AVX-state checks and scalar generated-kernel fallback; no non-AVX2 runtime VM validation |
| 3. Quantization | Partial | SmolLM Q8/BDQ8 v1 retained and tested; runtime AVX-512/AVX2 model Q8 GEMV and AVX-512 row quantization; no INT4 |
| 4. Memory/KV | Partial | Phase 4 context-capacity sweep and full-context profile; no mmap implementation |
| 5. Tokenizer/model breadth | Partial | Pinned byte/BPE tokenizer paths and SmolLM fixtures tested; no second checkpoint or general tokenizer.json support |
| 6. API/Python | Partial | Python native handles gain context-manager cleanup and closed-handle errors; no C API versioning or automatic ABI synchronization |
| 7. Final validation | In progress | Generic Release build and all 16 CTests pass; sanitizer and remaining stage validation pending |

No phase status implies production readiness. See [model support](./model_support.md),
[CPU backends](./cpu_backends.md), [memory management](./memory_management.md),
[quantization](./quantization.md), and the [benchmark report](../benchmarks/phase4_report.md).
