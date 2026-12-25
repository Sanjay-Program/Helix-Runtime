# Testing

CTest covers tensor, memory, thread, GEMM, graph, quantization, native model,
public API, tree, CV, scikit, unification, and benchmark fixture behavior.

The GEMM test also covers dispatched GEMV against a scalar reference for a
row/vector-tail shape (5x9) and representative model projection shapes
(384x128 and 128x512). These checks use explicit error handling, so they remain
active in Release builds where `assert` may be disabled.

## Public API test

`tests/test_public_api.c` is registered as `public_api`. It uses explicit
checks (not `assert`) and covers:

- `bdna_version` and `bdna_strerror` for all declared status codes;
- `bdna_detect_simd`, `bdna_simd_name`, and `bdna_simd_active_name`;
- `bdna_aligned_malloc` alignment and `bdna_aligned_free(NULL)`;
- tensor metadata, strides, element count, fill/get/set, reshape error code,
  transpose, slice, invalid arguments, and null arguments;
- graph creation, value creation, add, pre-compute tensor access, and null
  destroy safety.

## Python API test

`tests/test_python_api.py` is registered as `python_api` when Python 3 is
available. It loads `libbdna.so` via `BDNA_LIBRARY_PATH` and verifies runtime
init/shutdown, `Tensor.from_list`, `NativeTokenizer.byte_level` UTF-8
roundtrips and closed-handle errors, and missing-model error handling without
external weights.

## Native model fixture

The native model fixture is generated at test runtime and validates:

- Configuration parsing
- BDM1 weight loading
- Tokenizer encode/decode
- Prompt prefill
- Cached decode
- Greedy generation
- Resource destruction

## Pretrained checkpoint and parity

When configured with `BDNA_TINYSTORIES_MODEL`, CTest additionally loads the
actual external checkpoint, validates byte-tokenizer encode/decode, prefill,
near-context-limit prompt handling, and cached decode. The Safetensors suite rejects malformed/truncated JSON, duplicate tensor names,
non-F32 weights, invalid offsets, overflowing tensor shapes, missing required
weights, infinite weights/configuration, and weights exceeding the configured
model-memory limit. The extended C loader API also checks the returned error
status and diagnostic for malformed input, unsupported dtypes, missing files,
and insufficient configured memory.

When a pinned source directory is also supplied using
`BDNA_TINYSTORIES_REFERENCE_DIR`, the parity test loads its `gpt.py` and real
Safetensors checkpoint with CPU PyTorch. It checks token IDs, logits for the
prompt and every tested autoregressive KV-cache step, top-k/top-1 agreement,
and greedy generated-token IDs. Five prompts cover English, punctuation,
Tamil, emoji, and the 255-byte context boundary. The reference test is skipped
with an explicit reason when optional Python reference dependencies are
unavailable; it must not be reported as passed in that case.

`external_model_python_api` tests the compiled native shared library through
the public Python `ctypes` wrappers. Set `BDNA_LIBRARY_PATH` to test another
native library without overwriting the repository's existing build output.

For model-loader sanitizers, configure a separate Debug build with
`-DCMAKE_C_FLAGS=-fsanitize=undefined` (the project's Debug configuration
enables AddressSanitizer), build `test_model`, `test_safetensors`, and
`test_external_model`, and run their CTest entries with leak detection enabled.

The full Debug/ASan CTest run is not currently clean: 12/16 entries passed.
`memory` and `unification` report leaks in their existing test/runtime cleanup,
`test_benchmark` reports an out-of-bounds GBDT node read at
`src/tree/gbdt.c:32`, and the Python API test cannot load an ASan-instrumented
shared library unless the ASan runtime is preloaded into Python. The focused
native model, malformed Safetensors, and external-model sanitizer tests pass;
the Release Python API test passes. These broader findings are tracked as
unresolved rather than counted as passing sanitizer coverage.

## Fresh audit run (2026-12-25)

- Release configure/build: pass, GCC 15.3.1, CMake 3.31.11.
- Default CTest: **14/14 passed** (13 existing tests plus `public_api`).
  The 16-test count applies when the pinned SmolLM fixture is configured
  (`llama_smollm_reference`, `llama_smollm_q8_format`,
  `llama_smollm_q8_quality`).
- External TinyStories and SmolLM fixtures were not present in the checkout,
  so those optional tests were not registered or run.
- Debug/ASan and UBSan builds could not link on the audit host because the
  sanitizer runtime libraries were missing. That is an environment failure,
  not a passing sanitizer result.
- Warnings: unused parameter `beta` in `src/rl/rl_core.c`; unused variables in
  `tests/test_benchmark.c` and `tests/test_universal.c`.

## CI

`.github/workflows/ci.yml` configures, builds, and runs the default CTest suite
on Ubuntu with GCC and Clang. It does not configure external model fixtures or
sanitizers. Do not describe CI as passing until a run has actually completed.

## Adding a test

1. Add `tests/test_name.c`.
2. Use explicit checks for new assertions.
3. Register it in `CMakeLists.txt` under `if(BDNA_BUILD_TESTS)`.
4. Add the target name to the `-UNDEBUG` loop for GNU/Clang.
5. Run `ctest --test-dir build -R name --output-on-failure`.
