# BDNA documentation

Start with the README, then pick the path that matches your goal.

## New users

- [Installation](guides/installation.md) — system packages and requirements.
- [Building](guides/building.md) — CMake and Make builds.
- [First inference](guides/first-inference.md) — load a model and generate text.
- [Python integration](guides/python-integration.md) — `ctypes` API examples.
- [FAQ](FAQ.md) — common questions and limits.

## Architecture

- [Overview](architecture/overview.md) — components and data flow.
- [Runtime design](architecture/runtime-design.md) — initialization, ownership,
  error handling, build layout.
- [Tensor engine](architecture/tensor-engine.md) — descriptors, layouts,
  views, lifetime.
- [Graph execution](architecture/graph-execution.md) — SSA values, nodes,
  topological execution, autograd.
- [CPU kernels and dispatch](architecture/cpu_backends.md) — scalar, AVX2,
  AVX-512, NEON selection.
- [Model loading](architecture/model-loading.md) — BDM1, Safetensors, BDQ8,
  validation rules.
- [Inference pipeline](architecture/inference-pipeline.md) — tokenization,
  prefill, decode, sampling, generation.
- [Memory management](architecture/memory_management.md) — allocators, KV
  cache, budgets, measurements.
- [Model compatibility](architecture/MODEL_COMPATIBILITY.md) — exact verified
  checkpoints and rejected inputs.
- [Model support](architecture/model_support.md) — formats and architecture
  boundaries.
- [Tokenizer support](architecture/tokenizer_support.md).
- [Quantization](architecture/quantization.md).
- [Technical debt](architecture/TECHNICAL_DEBT.md).
- [Roadmap](BDNA_ARCHITECTURE_ROADMAP.md).

## Development

- [Contributing](../CONTRIBUTING.md)
- [Testing](development/TESTING.md)
- [Debugging](development/debugging.md)
- [Coding standards](development/coding-standards.md)
- [Build notes](development/BUILDING.md)

## Research and measurement

- [Correctness](research/correctness.md)
- [Benchmark methodology](research/benchmark-methodology.md)
- [Limitations](research/limitations.md)
- [Paper outline](research/PAPER_OUTLINE.md)
- [Benchmark results](benchmarks/RESULTS.md)
- [Benchmark reproducibility](../benchmarks/REPRODUCIBILITY.md)

## Project and release

- [Audit 2026-12-25](AUDIT_2026-12-25.md)
- [Current-state audit](BDNA_CURRENT_STATE_AUDIT.md)
- [Implementation inventory](architecture/IMPLEMENTATION_INVENTORY.md)
- [Release notes draft](release/RELEASE_NOTES_v0.1.0-experimental.md)
- [Release checklist](release/RELEASE_CHECKLIST.md)
- [Repository setup and SEO](community/SEO.md)
- [Good first issues](community/GOOD_FIRST_ISSUES.md)
- [Launch content drafts](community/LAUNCH.md)
- [Security policy](../SECURITY.md)
