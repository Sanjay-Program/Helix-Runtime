# Target architecture

The target is a modular native runtime with a portable CPU core and optional
backends. It is an incremental map from the verified code, not authorization
to rewrite every module.

```text
Public C runtime API
  Model handle (immutable weights and architecture)
  Inference context (mutable KV cache, scratch, request state)
       |
Model registry ---- Tokenizer interface ---- Weight-format readers
       |
Validated model tensors and metadata
       |
Transformer executor
  embedding / normalization / projections / causal attention / MLP / logits
       |
Backend dispatch
  portable scalar reference | x86 ISA kernels | ARM kernels | optional GPU
       |
Memory manager, resource budgets, diagnostics, profiling
       |
Optional serving adapter (queue, batching, streaming, cancellation)
```

## Boundaries and invariants

### Public API and ownership

- Keep the C API stable and explicit about status, allocation ownership and
  model/context lifetime.
- Separate a shared immutable model from per-request state. A context owns its
  KV cache, scratch, current position and cancellation state.
- No shared context mutation without synchronization; no implicit global
  thread count or allocator behavior.

### Model compatibility

- Register an architecture only after config parsing, tensor-name/shape
  mapping, tokenizer assets, special tokens, positional encoding, normalization,
  activation and output-head semantics are tested together.
- Keep model architecture and container format distinct. Safetensors support
  alone must never imply support for arbitrary Safetensors models.
- Preserve strict validation and diagnostics before allocating large tensors.

### Loading and memory

- Define weight ownership, alignment, data type, byte size and lifetime once.
- Prefer direct owned or memory-mapped weight views only after validation,
  unmapping and error paths are specified.
- Track model weights, context/KV storage, temporary scratch and process RSS
  separately; enforce configured limits before allocation.

### Tensor and graph

- Keep a scalar reference for every optimized operator.
- Specify shapes, strides, aliasing and overflow rules at the tensor boundary.
- Apply graph rewrites only when shape/type/alias conditions are proven and
  outputs match the unfused reference within the precision-specific tolerance.
- Use a graph planner where it materially helps multi-token prefill; do not
  force single-token decode through a heavyweight graph abstraction without
  evidence.

### CPU kernels and portability

- Compile generic code for a documented baseline ISA.
- Compile AVX2/AVX-512/NEON kernels in isolated target-specific units and
  select them only after runtime capability checks.
- Add shape-aware kernel selection and thread thresholds; small GEMV work may
  be slower when parallelized.
- Do not infer runtime support from compiler flags, declarations, or build
  success. Verify dispatch and fallback on machines/VMs lacking each feature.

### Quantization

- Treat each file encoding as a versioned format with test vectors.
- Separate decode/unpack, matrix kernels, scales/zero points, and quality
  evaluation.
- Keep F32 reference weights and results available for parity/regression.

### Serving and observability

- Keep serving optional and downstream of reliable context isolation.
- Profile timings by operator and phase without changing normal execution.
- Retain raw samples, environment, exact commands and configuration for every
  published result.

## Mapping from the current tree

| Target boundary | Current code | Gap |
|---|---|---|
| Public API | [include](../../include) | C API exists; model family and context ownership are narrow. |
| Tensor/memory | [src/core](../../src/core) | F32-oriented core with incomplete lifecycle/overflow guarantees. |
| Backend dispatch | [src/simd](../../src/simd) | Scalar/AVX2/NEON; build flags are not safely isolated by ISA. |
| Model reader/executor | [src/model/model.c](../../src/model/model.c) | BDM1 plus one validated external architecture; no general registry or model-format abstraction. |
| Graph/quantization | [graph_ir.c](../../src/graph/graph_ir.c), [quantize.c](../../src/quant/quantize.c) | APIs exist; LLM execution and quantized checkpoint parity are not established. |
| Serving | None verified | Build only after model/context lifecycle is split. |

The first target-architecture changes should reduce coupling and clarify
ownership, not create empty modules matching this diagram.
