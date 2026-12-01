# Testing

CTest covers tensor, memory, thread, GEMM, graph, quantization, native model, tree, CV, scikit, unification, and benchmark fixture behavior.

The GEMM test also covers dispatched GEMV against a scalar reference for a
row/vector-tail shape (5x9) and representative model projection shapes
(384x128 and 128x512). These checks use explicit error handling, so they remain
active in Release builds where `assert` may be disabled.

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
