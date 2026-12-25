# Runtime design

## Language and build

- C17 (`CMAKE_C_STANDARD 17`).
- CMake 3.16+ primary build; `Makefile` for a smaller library/test subset.
- Two library targets from the same sources: `bdna_static` and `bdna_shared`
  (`OUTPUT_NAME bdna`).
- Dependencies: pthreads, `libm`, and PCRE2 8-bit development files.
- Optional OpenMP flag: `-DBDNA_USE_OPENMP=ON`.
- Generic code is compiled for the compiler baseline target. On x86-64
  GNU/Clang builds, `src/simd/simd_avx2.c` and
  `src/simd/generated_kernels.c` receive `-mavx2;-mfma` as per-source options.
- Flags include `-Wall -Wextra -O3 -fPIC -ffast-math` globally. Release adds
  `-O3 -DNDEBUG -ffast-math -funroll-loops -fomit-frame-pointer`.
- Test executables get `-UNDEBUG` on GNU/Clang so `assert()` checks stay active.

`-ffast-math` permits floating-point reassociation and changes IEEE behavior.
The parity tests validate the pinned model paths under the current flags, not
every compiler or shape.

## Initialization and teardown

```c
bdna_init();
/* use the library */
bdna_deinit();
```

`bdna_init` and `bdna_deinit` are defined in `src/core/tensor.c`. The SIMD
dispatch table is initialized lazily with `pthread_once` from
`src/simd/simd_dispatch.c`. The thread pool uses
`bdna_threadpool_init` / `bdna_threadpool_shutdown`. The allocator and
workspace APIs live in `src/core/memory.c`.

Model objects have explicit lifecycle calls:

```c
bdna_model_t* model = bdna_native_model_load_safetensors(path, &config);
bdna_model_destroy(model);
```

Tokenizer objects have `bdna_model_tokenizer_destroy`.

## Ownership model

| Object | Owner | Release |
|---|---|---|
| Model weights, metadata, scratch, KV cache | `bdna_model_t` (shared/immutable weights plus embedded mutable state) | `bdna_model_destroy` |
| Legacy default context | Model object | `bdna_model_destroy` |
| Explicit contexts (`bdna_context_t`) | Caller, from `bdna_context_create` | `bdna_context_destroy` |
| Tokenizer | Caller | `bdna_model_tokenizer_destroy` |
| Tensors from `bdna_tensor_create` | Thread-local workspace or provided arena | Workspace reset or `bdna_allocator_destroy` |
| Graph | Caller | `bdna_graph_destroy` |
| Decoded strings | Caller | `bdna_model_string_free` |

`bdna_tensor_free` is a legacy no-op in the workspace model. Do not free a
workspace tensor individually and expect its memory to return immediately.

## Error handling

Public functions return `bdna_status_t` where a result can fail:

```c
typedef enum {
    BDNA_OK = 0,
    BDNA_ERR_NOMEM = -1,
    BDNA_ERR_SHAPE = -2,
    BDNA_ERR_DTYPE = -3,
    BDNA_ERR_DEVICE = -4,
    BDNA_ERR_IO = -5,
    BDNA_ERR_INVALID = -6,
    BDNA_ERR_UNSUPPORTED = -7,
    BDNA_ERR_QUANT = -8,
    BDNA_ERR_BACKEND = -9,
    BDNA_ERR_TIMEOUT = -10,
    BDNA_ERR_CORRUPT = -11,
    BDNA_ERR_ALIGN = -12,
    BDNA_ERR_BUSY = -13,
} bdna_status_t;
```

`bdna_strerror` maps status codes to text. Extended model loaders accept a
caller-owned diagnostic buffer
(`bdna_native_model_load_safetensors_ex`, `bdna_native_model_load_safetensors_q8_ex`,
`bdna_native_model_load_q8_ex`).

## Threading

- The general library exposes `bdna_parallel_for` and a thread pool.
- Model inference does not call the thread pool. Each model execution is
  single-threaded.
- Mutable inference state (KV cache, scratch, logits, RNG) must not be shared
  concurrently. Serialize access to one model or use separate model objects.
- The context API separates per-context state allocation, but concurrency
  behaviour has not been stress-tested. Treat one context per thread as the
  safe assumption.

## Platform support

| Platform | Status |
|---|---|
| Linux x86-64, GCC | Tested in this repository |
| Linux x86-64, Clang | CI configuration exists; see `.github/workflows/ci.yml` |
| Linux aarch64 | NEON code exists; not verified end-to-end |
| macOS | Not tested |
| Windows | Not tested; POSIX APIs and CMake flags are Linux/Unix oriented |

## Extension points

1. **Tensor operations:** add a function in `src/core` or `src/ops`, declare it
   in a public header only when tested.
2. **SIMD kernels:** add a scalar reference in `src/simd/simd_scalar.c`, an
   isolated target-specific implementation, and wire dispatch with a runtime
   feature check.
3. **Model adapters:** add config validation, tensor-name/shape mapping,
   tokenizer support, resource accounting, and an independent reference test.
   Do not accept a file just because the container parses.
4. **Python bindings:** declare `argtypes`/`restype` and add a fixture test
   under `tests/`.
