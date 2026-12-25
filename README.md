# BDNA

**Experimental native C17 runtime for CPU neural-network and transformer inference.**

Direct control over tensors, compute graphs, aligned memory, runtime-dispatched
SIMD kernels (AVX2/FMA, AVX-512 model GEMV, NEON, scalar fallback), strict
Safetensors/BDM1/BDQ8 model loading, and KV-cache autoregressive decoding —
with zero framework dependencies.

[![Build and test](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/ci.yml)
[![Release validation](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/release-validation.yml/badge.svg)](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/release-validation.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Status (`v0.1.0-experimental`):** Research and systems-engineering runtime.
> Reference-verified on two exact pretrained checkpoints (`TinyStories` byte-GPT
> and `SmolLM-135M` Llama). Not a production serving engine; see
> [Known limitations](#known-limitations).

[Architecture](#architecture) · [Quickstart](#5-minute-quickstart) ·
[Build](#build-from-source) · [Python](#python-integration) ·
[Benchmarks](#measured-performance) · [Parity](#correctness-and-parity) ·
[Docs](#documentation) · [Roadmap](#roadmap) · [Contributing](#contributing)

## 5-minute quickstart

```bash
git clone https://github.com/Sanjay-Program/Helix-Runtime.git
cd Helix-Runtime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure --parallel 1
./build/example_mlp
```

Example terminal output (Linux x86_64, GCC 15.3.1, AVX2 host):

```text
100% tests passed, 0 tests failed out of 15

BDNA MLP Example
SIMD: AVX2

Output probabilities (batch 0):
  class 0: 0.0833
  class 1: 0.0997
...
```

---

## What BDNA does

BDNA provides a C17 library that:

1. Creates and manipulates tensors and compute graphs.
2. Loads a small set of neural-network model formats directly.
3. Runs transformer inference on the CPU with a KV cache.
4. Exposes the same core through a Python `ctypes` wrapper.

It is built for developers who want to read, change, and measure every layer
of an inference runtime — from the weight loader to the GEMV loop.

## Why BDNA exists

Most ML runtimes hide the execution path behind large dependency stacks. BDNA
is a small, readable codebase where the tensor layout, graph scheduler, kernel
dispatch, model loader, and token loop are all visible C code. Every
performance number in this repository comes with its environment, raw data,
and a note on what it does not prove.

## Project status

| Area | Status |
|---|---|
| C17 static/shared library | Builds on Linux x86_64 with GCC and Clang |
| Tensor and graph APIs | Implemented; partial validation and dtype coverage |
| TinyStories byte-GPT inference | Reference-verified against pinned PyTorch |
| SmolLM-135M Llama F32 inference | Reference-verified against pinned Transformers |
| SmolLM-135M Q8 (BDQ8 v1) | Reference-tested; limited quality evidence |
| Python `ctypes` API | Tested for model, tokenizer, tensor, and graph calls |
| Batching / serving / GPU | Not implemented |

The **verified-inference claim** is deliberately narrow: one exact TinyStories
checkpoint and one exact SmolLM-135M checkpoint. For the full feature ledger,
read the [current-state audit](docs/BDNA_CURRENT_STATE_AUDIT.md) and the
[2026-12-25 audit](docs/AUDIT_2026-12-25.md).

## Feature overview

- **Tensor engine:** typed descriptors, shapes, strides, views, reshape,
  transpose, slice, sparse CSR metadata, block-sparse and ternary helpers.
- **Graph IR:** SSA values, DAG nodes, Kahn topological execution, optimization
  flags, basic autograd, graph save/load.
- **CPU kernels:** scalar reference implementations plus AVX2/FMA and NEON
  targets selected at runtime after CPUID/OS-state checks.
- **Model runtime:** BDM1 F32 packages, strict Safetensors F32 loading,
  Safetensors-to-Q8 loading, and BDQ8 v1 serialization.
- **Transformers:** LayerNorm/RMSNorm, RoPE, causal attention, GQA, GELU and
  SiLU, residual connections, tied embeddings, KV-cache prefill and decode.
- **Tokenizers:** TinyStories identity UTF-8 byte mapping and a tested
  Hugging Face ByteLevel BPE `tokenizer.json` path (requires PCRE2).
- **Python bindings:** `ctypes` wrappers with context-manager cleanup and
  explicit closed-handle checks.
- **Research utilities:** quantization helpers, tree ensembles, classic ML,
  computer-vision primitives, and experimental LLM helper kernels.

Many research utilities are isolated helpers with uneven test depth. Their
presence in a header is not a support guarantee. See
[Feature status by subsystem](docs/architecture/IMPLEMENTATION_INVENTORY.md).

## Architecture

```mermaid
flowchart TD
    UI["Python ctypes API\npython/bdna/__init__.py"] --> CAPI["Public C API\ninclude/bdna.h\ninclude/bdna_model.h"]
    CAPI --> MODEL["Model runtime\nsrc/model/model.c"]
    CAPI --> GRAPH["Graph IR\nsrc/graph/graph_ir.c"]
    CAPI --> TENSOR["Tensor engine\nsrc/core/tensor.c"]
    CAPI --> MEM["Memory\nsrc/core/memory.c\nsrc/core/thread.c"]
    GRAPH --> OPS["Operators and layers\nsrc/ops/blas.c\nsrc/nn/*"]
    TENSOR --> SIMD["Kernel dispatch\nsrc/simd/simd_dispatch.c"]
    OPS --> SIMD
    MODEL --> SIMD
    SIMD --> SCALAR["Scalar kernels\nsrc/simd/simd_scalar.c"]
    SIMD --> AVX2["AVX2/FMA kernels\nsrc/simd/simd_avx2.c\nsrc/simd/generated_kernels.c"]
    SIMD --> NEON["NEON kernels\nsrc/simd/simd_neon.c"]
    MODEL --> FILES["BDM1 / Safetensors / BDQ8\nweights outside the repository"]
```

### Inference & KV-cache execution flow

```mermaid
flowchart LR
    LOAD["bdna_native_model_load_safetensors_ex\nStrict header + finite-weight checks"] --> CFG["Model & KV-cache allocation\nF32 or row-wise Q8 weights"]
    CFG --> PREFILL["bdna_model_prefill\nSerial token-by-token KV fill"]
    PREFILL --> DECODE["bdna_model_decode / bdna_model_generate\nRMSNorm/LayerNorm -> QKV + RoPE -> Causal/GQA -> MLP"]
    DECODE -->|"AVX-512 / AVX2 / Scalar GEMV"| LOGITS["Logits & sampling\ngreedy / temp / top-k / top-p"]
    LOGITS -->|"next token"| DECODE
```

Key documents:

- [Runtime design](docs/architecture/runtime-design.md)
- [Tensor engine](docs/architecture/tensor-engine.md)
- [Graph execution](docs/architecture/graph-execution.md)
- [CPU kernels and dispatch](docs/architecture/cpu_backends.md)
- [Model loading](docs/architecture/model-loading.md)
- [Inference pipeline](docs/architecture/inference-pipeline.md)
- [Memory management](docs/architecture/memory_management.md)

## Supported operations

Implemented in the verified model paths:

| Operation | Where |
|---|---|
| Token and position embeddings | `src/model/model.c` |
| LayerNorm (TinyStories) and RMSNorm (Llama) | `src/model/model.c`, `src/ops/blas.c` |
| RoPE, including cached and YaRN helpers | `src/model/model.c`, `src/ops/blas.c` |
| Causal self-attention and GQA | `src/model/model.c` |
| SwiGLU / GELU MLP blocks | `src/model/model.c` |
| KV-cache prefill and incremental decode | `src/model/model.c` |
| Greedy, temperature, top-k, top-p sampling | `src/model/model.c` |

The general tensor/graph API exposes more operations (convolution, pooling,
matmul, norm, activations, attention, MoE, SSM, LoRA, RL, CV, GNN, speech
helpers). Some are experimental. The [implementation inventory](docs/architecture/IMPLEMENTATION_INVENTORY.md)
lists their evidence level.

## Supported model formats

| Format | Precision | Status |
|---|---|---|
| BDM1 native package | F32 | Tested with synthetic `bdna-tiny-decoder` fixture |
| Safetensors subset | F32 | Tested with strict header, shape, offset, and finite-value checks |
| BDQ8 v1 | Row-wise INT8 weights + F32 norms/scales | Tested for format round-trip; SmolLM quality evidence only |
| GGUF | — | Not supported |
| ONNX | — | Parser/scaffold exists; execution is not verified |
| Quantized Safetensors | — | Not supported directly |

Supported architectures are adapter-specific:

- `tinystories-byte-gpt-v1` — exact `holland202/tiny-stories-1m` byte-GPT.
- `llama-hf-f32-v1` — exact pinned `HuggingFaceTB/SmolLM-135M` Llama model.

See [Model compatibility](docs/architecture/MODEL_COMPATIBILITY.md) for exact
tensor names, shapes, checkpoint hashes, and rejected configurations.

## Hardware backends

| Backend | Status |
|---|---|
| CPU scalar | Default portable path |
| x86-64 AVX2/FMA | Runtime-dispatched; AVX2 translation units isolated from baseline |
| x86-64 AVX-512 | Guarded model GEMV and Q8 row quantization paths |
| ARM NEON | Implemented in `src/simd/simd_neon.c`; not tested end-to-end on this project's hosts |
| CUDA / Metal / GPU | Not implemented; CMake options and header enum values exist only as stubs |

No non-AVX2 or ARM host was available for full fallback testing. See
[CPU backends](docs/architecture/cpu_backends.md).

## Installation

Requirements:

- C17 compiler (GCC or Clang tested; MSVC is not tested).
- CMake 3.16 or newer.
- POSIX threads and `libm`.
- PCRE2 8-bit development files (`pcre2-devel`, `libpcre2-dev`). Required at
  configure time because the Hugging Face tokenizer path uses PCRE2.
- Optional for parity tests: Python 3, NumPy, PyTorch, `safetensors`,
  Transformers. These are test dependencies only.

See the [installation guide](docs/guides/installation.md) for distro commands.

## Build from source

```bash
# Release build with tests and benchmarks
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

The default build needs no model files. It creates `libbdna.a`, `libbdna.so`,
test executables, examples, and benchmark executables.

Optional model fixtures are supplied out of tree:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_TINYSTORIES_MODEL=/path/to/model.safetensors \
  -DBDNA_TINYSTORIES_REFERENCE_DIR=/path/to/pinned/reference
```

or

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_LLAMA_MODEL=/path/to/model.safetensors \
  -DBDNA_LLAMA_CONFIG=/path/to/config.json \
  -DBDNA_LLAMA_REFERENCE_DIR=/path/to/tokenizer/dir
```

A `Makefile` is also provided for the core library and a subset of tests
(`make test`). See [docs/development/BUILDING.md](docs/development/BUILDING.md).

## First inference example

BDNA does not ship model weights. You must download the pinned checkpoint
yourself and keep it outside the repository.

TinyStories byte-GPT (F32 Safetensors):

```c
#include "bdna_model.h"
#include <stdio.h>

int main(void) {
    bdna_model_config_t config;
    if (bdna_model_config_tinystories_byte_gpt(&config) != BDNA_OK) return 1;

    bdna_model_t* model = NULL;
    char error[192];
    if (bdna_native_model_load_safetensors_ex(
            "/path/to/model.safetensors", &config, &model,
            error, sizeof(error)) != BDNA_OK) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }

    const char* prompt = "Once upon a time";
    int tokens[256];
    size_t count = 0;
    bdna_model_tokenizer_t* tok = bdna_model_tokenizer_byte_level_create();
    bdna_model_tokenizer_encode(tok, prompt, tokens, 256, &count);

    bdna_model_prefill(model, tokens, count);

    bdna_generation_config_t gen = {
        .temperature = 0.0f, .top_k = 0, .top_p = 1.0f,
        .max_new_tokens = 32, .seed = 1
    };
    int out[32];
    size_t out_count = 0;
    bdna_model_generate(model, tok, tokens, count, &gen,
                        out, 32, &out_count);

    char* text = NULL;
    bdna_model_tokenizer_decode(tok, out, out_count, &text);
    fputs(text ? text : "", stdout);
    bdna_model_string_free(text);
    bdna_model_tokenizer_destroy(tok);
    bdna_model_destroy(model);
    return 0;
}
```

The full walkthrough, including the SmolLM Llama configuration, is in
[docs/guides/first-inference.md](docs/guides/first-inference.md).

## Python integration

```python
from bdna import NativeModel, NativeTokenizer, GenerationConfig

tok = NativeTokenizer.from_huggingface("/path/to/tokenizer.json")
prompt_ids = tok.encode("Hello, world!")

with NativeModel("/path/to/config.json", "/path/to/model.safetensors") as model:
    gen = GenerationConfig(0.0, 0, 1.0, 16, 1)
    out_ids = model.generate(tok, prompt_ids, gen)
    print(tok.decode(out_ids))
```

For TinyStories, use `NativeModel.tinystories("/path/to/model.safetensors")`
and `NativeTokenizer.byte_level()`.

Set `BDNA_LIBRARY_PATH` if `libbdna.so` is not in the default location. See
[docs/guides/python-integration.md](docs/guides/python-integration.md).

## Benchmark methodology

Benchmarks must be reproducible and honest:

- Release build with the exact compiler, flags, CPU, OS, and kernel recorded.
- Warm-ups before timed repetitions.
- Raw samples retained next to medians, ranges, and percentiles.
- Prefill, cached decode, load time, peak RSS, and CPU efficiency reported
  separately. Never mix tokens/s, decode steps/s, and byte-tokens/s.
- Quality (parity, perplexity, top-1 agreement) reported with speed.
- Comparisons use the same model, tokenizer, prompt, precision, context,
  thread count, and measurement protocol.

Existing harnesses and raw data:

- [benchmarks/README.md](benchmarks/README.md)
- [benchmarks/REPRODUCIBILITY.md](benchmarks/REPRODUCIBILITY.md)
- [Benchmark methodology](docs/research/benchmark-methodology.md)
- [Benchmarking guide](docs/guides/benchmarking.md)

## Measured performance

These are **historical measurements on named hosts**. They do not predict
other hardware, compilers, or builds. Re-run the commands to measure your own
system.

### TinyStories byte-GPT, F32, 1 thread (BDNA vs CPU PyTorch 2.15.0)

Host: Intel Core i3-1125G4, Linux, GCC 16.2.0 Release. Workload: 4.08 MB
checkpoint (`1,018,624` parameters), prompts encoded as raw ASCII bytes,
greedy decoding, 10 repetitions after 5 warm-ups. Source:
[COMPETITIVE_CPU_RESULTS.md](docs/benchmarks/COMPETITIVE_CPU_RESULTS.md) and
[COMPETITIVE_COMPARISON.md](docs/benchmarks/COMPETITIVE_COMPARISON.md).

| Prompt (bytes) | Decode calls | BDNA prefill (tok/s) | PyTorch prefill (tok/s) | BDNA decode (tok/s) | PyTorch decode (tok/s) | Decode ratio | Peak RSS (BDNA / PyTorch) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | **3,084** | 2,237 | **3,306** | 222 | **14.92x** | **17.32** / 277.78 MiB |
| 64 | 32 | 3,044 | **5,465** | **3,073** | 227 | **13.56x** | **17.45** / 277.78 MiB |
| 128 | 32 | 2,823 | **6,442** | **2,668** | 206 | **12.97x** | **17.45** / 277.78 MiB |
| 192 | 32 | 2,542 | **7,417** | **2,308** | 210 | **10.98x** | **17.45** / 277.78 MiB |
| 255 | 1 | 2,393 | **7,246** | **2,291** | 193 | **11.87x** | **17.45** / 277.78 MiB |

- **Warm model load:** `8.00 ms` median (BDNA, 90 samples) vs `26.06 ms` median (PyTorch, 10 samples) — `3.26x` faster warm load.
- **Process footprint:** `17.3–17.7 MiB` vs `277.8 MiB` (`~93.7%` lower process RSS, which includes Python + PyTorch runtime overhead).
- **Where PyTorch won:** 64–255-byte prefill (`5,465–7,417` vs `2,393–3,044` byte-tokens/s) because BDNA prefill is currently serial token-by-token.

![TinyStories cached decode throughput](docs/benchmarks/assets/tinystories_decode.svg)
![TinyStories prefill throughput](docs/benchmarks/assets/tinystories_prefill.svg)
![TinyStories peak process RSS](docs/benchmarks/assets/tinystories_peak_rss.svg)

### Runtime & cost comparison across ML frameworks

The table below compares **runtime footprint and scope** honestly. No
unmeasured speed claim is made against `llama.cpp`, `ONNX Runtime`, or
`TensorFlow`.

| Dimension | BDNA (`v0.1.0-experimental`) | PyTorch (CPU) | TensorFlow | `llama.cpp` | ONNX Runtime |
|---|---|---|---|---|---|
| Implementation | Native C17 + AVX2/FMA/AVX-512/NEON | Python + C++/ATen | Python + C++ | C/C++ (GGML) | C++ |
| External runtime deps | `libm`, `pthreads`, `pcre2-8` | Python + `torch` (~278 MiB RSS on TinyStories) | Python + `tensorflow` | Minimal C/C++ | `onnxruntime` |
| TinyStories F32 (1T) | Measured: 2,291–3,306 decode tok/s, 17.5 MiB RSS | Measured: 193–239 decode tok/s, 277.8 MiB RSS | Not benchmarked | Not tested (checkpoint adapter absent) | Not tested (no ONNX export) |
| Model formats | BDM1 F32, Safetensors F32, BDQ8 v1 | PyTorch / Safetensors | SavedModel / TFLite | GGUF | ONNX |
| Quantization | Row-wise Q8 (SmolLM-135M) | TorchAO / dynamic | TFLite INT8/FP16 | K-quants, IQ, Q4–Q8 | INT8 / QDQ |
| Multi-model / GPU / serving | Experimental (2 verified checkpoints, CPU-only, 1T) | Broad ecosystem, GPU, serving | Broad ecosystem, GPU/TPU | Broad Llama/LLM ecosystem, GPU | Broad ONNX ops, EPs |

### SmolLM-135M Llama, F32 and Q8, 1 thread

Host: Linux, GCC 15.3.1 Release, shared development laptop. Workload: four
prompt tokens, four decode steps, one warm-up and three independent samples
per precision. Source:
[`smollm_f32_q8_gcc1531_baseline.json`](benchmarks/results/phase4/smollm_f32_q8_gcc1531_baseline.json).

| Precision | Load median (range) | Prefill median | 4-step decode median | Peak RSS median |
|---|---:|---:|---:|---:|
| F32 | 616.98 ms (479.15–722.21) | 111.90 ms | 110.85 ms | 530,144 KiB |
| Q8 | 341.03 ms (183.42–414.20) | 46.55 ms | 43.21 ms | 136,904 KiB |

Load variance was high on this shared host. Q8 reduces weight memory but keeps
F32 activations and KV cache. See
[phase4_report.md](docs/benchmarks/phase4_report.md).

## Correctness and parity

| Check | Result |
|---|---|
| TinyStories logit comparison | 9,728 F32 values across 38 vectors; max abs error `1.7166138e-5`; cosine similarity `0.999999999999929` |
| TinyStories greedy agreement | 38/38 token IDs |
| TinyStories top-5 sets | 190/190 |
| SmolLM F32 logits | 53 logit vectors; max abs error `1.0299683e-4`; top-1 `53/53` |
| SmolLM tokenizer | 12 fixtures matched pinned Transformers tokenizer |
| SmolLM Q8 logits | 48/53 top-1 matches; prompt perplexity +7.36%; 16/16 greedy steps |
| Automated CTest | 15/15 pass in fresh default Release builds (GCC 15.3.1 and Clang 21.1.8, including `public_api` and `python_api`); 16/16 when the SmolLM fixture is configured (historical run) |

Details: [Correctness](docs/research/correctness.md),
[RESULTS.md](docs/benchmarks/RESULTS.md),
[MODEL_COMPATIBILITY.md](docs/architecture/MODEL_COMPATIBILITY.md).

## Repository layout

```text
include/            Public C headers: bdna.h, bdna_model.h, bdna_tensor.h,
                    bdna_memory.h
src/core/           Tensor, memory, threads, math, fp16, AMP, distributed
src/simd/           Detection, dispatch, scalar, AVX2, NEON, generated kernels
src/ops/ src/nn/    BLAS, layers, activations, optimizers, MoE, SSM, LoRA
src/graph/          Graph IR, topo sort, execution, backward
src/model/          BDM1, Safetensors, BDQ8, TinyStories, SmolLM execution
src/nlp/            Generic tokenizer demonstration (not the verified path)
src/quant/          Quantization helpers
src/cv/ src/tree/   Experimental CV, tree ensembles, classic ML, GNN, RL,
src/rl/ src/gnn/    speech, graph-ML helpers
src/pipeline/       Datasets, decoding, placeholder pipelines
tests/              CTest C suites, Python API test, reference parity tests
benchmarks/         C/Python harnesses and raw JSON/Markdown results
examples/           Small C and Python usage examples
python/bdna/        ctypes Python bindings
docs/               Architecture, guides, benchmarks, research, release, community
```

## Documentation

- [Documentation index](docs/README.md)
- [Architecture overview](docs/architecture/overview.md)
- [Installation](docs/guides/installation.md) · [Building](docs/guides/building.md) ·
  [First inference](docs/guides/first-inference.md) ·
  [Python integration](docs/guides/python-integration.md) ·
  [Model format](docs/guides/model-format.md) · [Benchmarking](docs/guides/benchmarking.md)
- [Testing](docs/development/TESTING.md) · [Debugging](docs/development/debugging.md) ·
  [Coding standards](docs/development/coding-standards.md)
- [Correctness](docs/research/correctness.md) ·
  [Benchmark methodology](docs/research/benchmark-methodology.md) ·
  [Limitations](docs/research/limitations.md) ·
  [Paper outline](docs/research/PAPER_OUTLINE.md)
- [Repository audit 2026-12-25](docs/AUDIT_2026-12-25.md)
- [FAQ](docs/FAQ.md)

## Testing

```bash
ctest --test-dir build --output-on-failure
```

Default tests cover tensor operations, memory, threads, GEMM/GEMV dispatch,
graph execution, native model lifecycle, quantization, malformed Safetensors
input, tree ensembles, CV, classic ML, unification, and benchmark fixtures.

Optional fixture tests require external weights and are not run by default.
Sanitizer and cross-platform coverage remain incomplete. See
[Testing](docs/development/TESTING.md) for exact coverage and known gaps.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| CMake fails with `PCRE2 8-bit development files are required` | Install `libpcre2-dev` (Debian/Ubuntu) or `pcre2-devel` (Fedora). |
| Python prints `Could not load BDNA shared library` | Build `bdna_shared` and set `BDNA_LIBRARY_PATH` to the `.so` path. |
| CTest tests are skipped | External fixture paths were not configured. This is expected for the default build. |
| Model load fails with a budget error | The configured `memory_limit_bytes` is below the requested model, KV cache, and scratch size. |
| Model load rejects a tensor | BDNA validates exact tensor names, shapes, dtypes, and finite values. Check the pinned checkpoint revision. |
| ASan link fails with missing `libasan` | Your toolchain's ASan runtime is not installed or not on the linker path. This does not affect Release builds. |

## Known limitations

- Only two exact pretrained checkpoints have reference-verified parity.
- Q8 quality evidence is SmolLM-only. INT4 is not implemented.
- Prefill is serial (one token at a time). Model inference is single-threaded.
- One mutable KV/scratch context is embedded per model. There is no request
  scheduler, continuous batching, streaming API, or serving layer.
- No GPU, CUDA, Metal, or distributed execution.
- No GGUF, general ONNX execution, or sharded checkpoint support.
- `-ffast-math` is enabled globally, which can change floating-point behavior.
- Test assertions are explicitly re-enabled with `-UNDEBUG` on GNU/Clang.
- Memory limits cover model-owned allocations, not total process RSS.
- Many experimental headers expose helper APIs with partial test coverage.
- The repository's current remote is named `Helix-Runtime`; the project name is
  BDNA. See the [audit](docs/AUDIT_2026-12-25.md).

## Roadmap

**Completed / verified**

- Reference-verified TinyStories and SmolLM-135M inference.
- Q8 weight-only path for SmolLM with BDQ8 v1 serialization.
- Runtime SIMD dispatch and isolated AVX2 translation units.
- Memory accounting and full-context profiling.

**In progress**

- Stronger input validation, sanitizer coverage, and cross-platform CI.
- Documentation and release preparation.

**Planned**

- Held-out Q8 quality evaluation; INT4 feasibility.
- Per-request inference contexts and isolation tests.
- Batched causal prefill and measured kernel improvements.
- More exact model adapters with pinned reference fixtures.
- Stable versioned C ABI and Python ABI checks.

**Research ideas (not implemented)**

- Thread scaling for inference.
- mmap-backed or streamed weight loading.
- Optional hardware backend behind a tested boundary.
- Request scheduling, prefix caching, continuous batching.

See [BDNA_ARCHITECTURE_ROADMAP.md](docs/BDNA_ARCHITECTURE_ROADMAP.md) and
[docs/architecture/ROADMAP.md](docs/architecture/ROADMAP.md).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. In
short: keep changes small, preserve existing public APIs, add a test for
behavior changes, do not add unverified claims to the docs, and keep model
weights out of the repository.

Good starting points are listed in
[docs/community/GOOD_FIRST_ISSUES.md](docs/community/GOOD_FIRST_ISSUES.md).

## Security

Report security issues privately as described in [SECURITY.md](SECURITY.md).
Do not open a public issue for an exploitable vulnerability. Never commit API
tokens, credentials, or model files.

## License & Attribution

Created and maintained by **Sanjay Murugadoss**.

BDNA is released under the [MIT License](LICENSE). The license was already MIT
in the repository and is preserved. Pretrained checkpoints used in optional
tests have their own licenses:

- TinyStories (`holland202/tiny-stories-1m`): weights CDLA-Sharing-1.0,
  reference code MIT.
- SmolLM-135M (`HuggingFaceTB/SmolLM-135M`): Apache-2.0 as stated by its model
  card.

PCRE2 is a build/runtime dependency under its own BSD-style license.

## Citation

See [CITATION.cff](CITATION.cff) for the machine-readable citation entry. A
short text form:

> Sanjay Murugadoss. *BDNA: An Experimental Native C Runtime for Neural
> Network Inference.* `v0.1.0-experimental` (2026-12-25).
> https://github.com/Sanjay-Program/Helix-Runtime

BDNA has not been peer reviewed or published. Do not cite it as a validated
benchmark or peer-reviewed system. A paper outline is available at
[docs/research/PAPER_OUTLINE.md](docs/research/PAPER_OUTLINE.md).
