# Changelog

All notable changes to BDNA are recorded in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) once public releases begin.

## [Unreleased]

### Documentation

- Added an evidence-based repository audit (`docs/AUDIT_2026-12-25.md`).
- Rewrote `README.md` as the project landing page with verified claims only.
- Added architecture, guide, development, research, release and community
  documentation under `docs/`.
- Added `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  `CITATION.cff`, `AUTHORS.md`, `.editorconfig` and `.gitattributes`.
- Added GitHub issue templates, a pull request template, and Linux CI
  workflows for build/test and release validation.

### Infrastructure

- Added `tests/test_public_api.c` and registered it as the `public_api` CTest
  entry. It covers error strings, version, SIMD detection, aligned
  allocation, tensor metadata, and graph error handling.
- Added `tests/test_python_api.py` and registered it as the `python_api`
  CTest entry (when Python 3 is found) for weight-free `ctypes` smoke checks.
- Fixed duplicate `src/cv/image.c` entry in `CMakeLists.txt`, fixed compiler
  warnings under GCC/Clang, replaced `INFINITY` uses in `simd_avx2.c` and
  `model.c` with `-FLT_MAX` / integer-bit finite checks safe under
  `-ffast-math`, and fixed a relative link in `docs/architecture/cpu_backends.md`.

## [0.1.0-experimental] — not released

This is a prepared release identifier. No tag or GitHub release has been
published from this repository. See
[docs/release/RELEASE_NOTES_v0.1.0-experimental.md](docs/release/RELEASE_NOTES_v0.1.0-experimental.md)
and [docs/release/RELEASE_CHECKLIST.md](docs/release/RELEASE_CHECKLIST.md).

### Verified in the current tree

- Native C17 CMake library with static and shared targets, pthreads, PCRE2
  (mandatory for the Hugging Face tokenizer path) and optional OpenMP.
- Tensor engine with dense/sparse metadata, views, reshape, transpose, slice
  and elementwise utilities.
- Graph IR with SSA values, topological execution, backward pass hooks and
  optimization flags.
- Scalar, AVX2/FMA and NEON kernels with runtime dispatch; isolated AVX2
  translation units and guarded AVX2/AVX-512 model GEMV.
- BDM1 F32 model package loading, strict Safetensors F32 loading, and opt-in
  SmolLM row-wise Q8/BDQ8 v1 serialization.
- Reference-verified inference for the pinned TinyStories byte-GPT checkpoint
  and the pinned SmolLM-135M F32/Q8 Llama checkpoint.
- Python `ctypes` bindings for tensors, graphs, optimizers, model execution
  and tokenizers.
- CTest suite (13 tests in a fresh default build, 16 with the external
  SmolLM fixture) and benchmark harnesses with retained raw JSON results.

### Known limitations

- Two reference-verified model architectures only; no GGUF, ONNX execution,
  batching, request scheduling, or accelerator backend.
- Prefill is serial token-by-token; model execution is single-threaded.
- Model-owned state is one mutable context per model instance.
- No released binary packages, Python wheel on PyPI, or production serving.
