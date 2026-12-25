# Stage B1: Inference-context ownership audit

**Status:** audit completed before Stage B implementation  
**Evidence:** current C17 model loader/execution code, public model header,
Python `ctypes` wrapper, CMake tests, and the assertion-enabled Release
baseline in `/var/tmp/bdna-stage-b-baseline`.

## Baseline

The pre-change build used GNU 16.2.0, Release with the repository's
`-UNDEBUG` test options, and the pinned SmolLM-135M checkpoint. It built
single-job and passed **16/16 sequential CTests in 39.33 seconds**, including
F32 reference and Q8 format/quality checks. This is a baseline only; it does
not validate independent contexts.

## Ownership inventory

| Resource or field | Current owner | Mutability and context implication |
|---|---|---|
| `bdna_model_config_t` | Model | Read-only during inference; a context may impose a lower token limit without changing shared configuration. |
| Weight descriptors, tensor names/shapes, F32 payloads, Q8 payloads/scales | Model | Built during load and read during inference. Shared by contexts; no inference path should mutate them. |
| `quantized`, weight count, weight-payload accounting | Model | Set during load and read after load. |
| `k_cache`, `v_cache`, `cache_capacity`, `cache_length` | `bdna_model_state_t`, currently embedded in model | KV contents and current position are request-specific; reset only rewinds logical position, and subsequent attention visits positions `0..position`. Must become context-owned. |
| `hidden`, `normalized`, `q`, `k`, `v`, `attn`, `gate`, `up`, `qkv`, `scores` | `bdna_model_state_t` | Mutable temporary activations and attention scratch; must be independently allocated for each context. |
| `logits`, `logits_valid` | `bdna_model_state_t` | Request-specific output and validity state; must not be shared. |
| `rng_state` | `bdna_model_state_t` | Sampling state; must be per context. Existing legacy generation reseeds this state from `bdna_generation_config_t.seed`. |
| Tokenizer vocabulary, merge tables, special-token arrays, PCRE2 pattern | Tokenizer | Initialized during tokenizer load and read during encode/decode. BPE match data is allocated per encode call; no request buffer is stored on the tokenizer. |
| SIMD dispatch table and initialized flag | Process-global | Lazy initialization is unsynchronized and can race on the first concurrent model GEMV calls. Make initialization one-time and thread-safe before claiming parallel context support. |
| `bdna_simd_name` formatting buffer | Process-global static buffer | Not used in model inference, but concurrent calls can race; use thread-local storage or otherwise make the helper safe. |
| `find_key_value_string` parser buffer | Process-global static buffer in `model.c` | Used while parsing configuration, not during inference; concurrent model configuration loads can race. Make its temporary storage thread-local. |
| Tensor RNG and general thread-pool pointer | Process-global (`tensor.c`, `thread.c`) | Separate tensor/thread-pool APIs, not used as request state by the audited model-local inference path. Their broader API thread-safety is outside this Stage B change and must not be implied by context support. |

## Allocation and lifecycle map

Model loading allocates the model object and weight-descriptor array, then
per-tensor names and F32 or Q8 payloads/scales. Safetensors Q8 conversion also
uses a temporary source row, freed before returning. Runtime allocation then
creates two full KV arrays and eleven F32 scratch/logit arrays. The runtime
allocation helper performs checked dimension arithmetic and partial arrays
are released by model destruction.

The same model destruction path currently frees both immutable model data and
the embedded runtime state. Consequently the current API cannot unload model
weights while independent request state remains active. Existing memory
statistics combine model payload/metadata with the model's one KV cache and
scratch; they do not represent total process RSS or allocator overhead.

The planned context allocation will reuse the existing cache/scratch shapes,
scaled to the context token limit. It will not copy model weights. Accounting
will report shared model memory separately from each context's requested
private allocations; a context budget is not an operating-system RSS cap.

## Execution and concurrency findings

`bdna_model_prefill`, `bdna_model_decode`, `bdna_model_generate`, and logits
access all mutate or read the embedded state. They remain the backward
compatible default-context surface and still require callers to serialize
operations on one model handle.

The model-local transformer and GEMV paths use model weights as inputs and
write through state-owned buffers. This is suitable for parallel execution
once every request has separate state and first-use SIMD dispatch is
synchronized. Calls on one context will be guarded against overlapping
operations; destroying a context must still be externally synchronized with
all uses of that handle.

Model/tokenizer destruction frees resources directly today. Stage B will pin
the model while contexts exist: destroying the model handle closes it to new
contexts and releases the default state, while shared weights remain alive
until the final context is destroyed. Existing callers that do not create
contexts retain the existing load/use/destroy lifecycle.

## Python ownership findings

`NativeModel` owns the native model pointer and exposes context-manager,
explicit-close, and closed-handle checks. It currently has no inference
context wrapper. The new Python context will retain its `NativeModel` object,
own a native context pointer, provide `close`/context-manager support, and
check its own closed state. Existing model methods remain available on the
legacy default context.

## Implementation plan

1. Extract reusable per-state allocation/free and memory accounting while
   retaining the embedded state as the legacy default context.
2. Add an opaque context with independent KV/scratch/logits/RNG, model-lifetime
   tracking, reset, prefill, next-token decode, logits, and memory-stat APIs.
3. Make shared SIMD first-use initialization safe; document the threading
   contract and preserve legacy model calls.
4. Add C isolation, reset/destruction, model-lifetime, quota, RNG, and parallel
   tests using the repository's small generated BDM1 test model; add Python
   context lifecycle coverage.
5. Add a reproducible context benchmark and update architecture, API,
   Python, debt, and benchmark documentation with measured evidence.
6. Re-run assertion-enabled single-job Release build/tests and available
   ASan/UBSan/TSan configurations; report unavailable or incomplete evidence
   explicitly.
