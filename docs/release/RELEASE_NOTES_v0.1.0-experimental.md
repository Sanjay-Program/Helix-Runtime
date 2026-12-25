# BDNA v0.1.0-experimental — release notes (draft)

**Status:** prepared draft. No tag, GitHub release, or package has been
published. Do not present this as a released version.

## Summary

First prepared public snapshot of BDNA, an experimental native C17 runtime for
neural-network and small-model transformer inference on the CPU.

## What is included

- C17 CMake library with static and shared targets.
- Public headers: `bdna.h`, `bdna_tensor.h`, `bdna_memory.h`, `bdna_model.h`.
- Tensor engine, graph IR, SIMD dispatch (scalar, AVX2/FMA, NEON), and a broad
  set of experimental ML/CV/tree/RL/GNN helper APIs.
- Strict model loaders: BDM1 F32, Safetensors F32 subset, constrained config
  JSON, and BDQ8 v1 serialization.
- Reference-verified inference for the pinned TinyStories byte-GPT checkpoint
  and the pinned SmolLM-135M Llama checkpoint (F32; opt-in Q8).
- Python `ctypes` bindings.
- CTest suite and retained benchmark harnesses/raw results.
- Documentation, contribution guide, security policy, code of conduct,
  citation metadata, issue/PR templates, and Linux CI workflows.

## Verified platform for this draft

| Item | Value |
|---|---|
| OS | Linux x86-64 |
| Compiler | GCC 15.3.1 |
| CMake | 3.31.11 |
| Build | Release |
| Default CTest | 14/14 passed after adding `public_api` |
| External fixtures | Not present on the audit host; not rerun |
| Sanitizers | Not verified on the audit host (missing runtime libraries) |

Historical external-fixture results: 16/16 CTest with the SmolLM fixture on
GCC 15.3.1 and GNU 16.2.0. Treat these as historical, not re-measured in this
snapshot.

## Build and test

```bash
sudo apt-get install -y build-essential cmake libpcre2-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

## Reproducibility

- Model weights are external. Verify pinned revisions and SHA-256 hashes from
  `docs/architecture/MODEL_COMPATIBILITY.md`.
- Benchmark commands and raw data are in `benchmarks/REPRODUCIBILITY.md`.
- Do not overwrite historical results under `benchmarks/results/`.

## Known limitations

See `docs/research/limitations.md` and `docs/AUDIT_2026-12-25.md`.

## Version metadata note

Code, CMake, and Python packaging currently report `2.0.0`. The maintainer
should align these strings with the chosen public version before tagging. No
tag or release was created by this preparation.

## Source archive guidance

Use a Git archive of the tagged commit so build artifacts, local build
directories, virtual environments, model weights, and untracked files are
excluded:

```bash
git archive --format=tar.gz --prefix="bdna-v0.1.0-experimental/" \
  -o bdna-v0.1.0-experimental-source.tar.gz v0.1.0-experimental
```

The `.github/workflows/release-validation.yml` workflow also produces a source
archive artifact from the checked-out commit.

## Checksums

Not prepared. Generate SHA-256 checksums of the final source archive after the
tag is created.
