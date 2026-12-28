# Helix Runtime

**High-performance native C17 CPU inference runtime for quantized large language models (GGUF, `Q4_K` / `Q6_K`, AVX2 & AVX-512 VNNI).**

Helix Runtime (formerly BDNA) executes pretrained `Qwen3` GGUF models directly on commodity CPUs with a 16-row cacheline-aligned repacking engine (`p16`), dynamic KV-cache growth, tiled online-softmax attention, lossless adaptive n-gram speculative decoding, and zero dependency on `llama.cpp`, GGML, PyTorch, or GPUs.

[![Build and test](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/ci.yml)
[![Release validation](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/release-validation.yml/badge.svg)](https://github.com/Sanjay-Program/Helix-Runtime/actions/workflows/release-validation.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C17](https://img.shields.io/badge/C-17-lightgrey.svg)](CMakeLists.txt)
[![Version](https://img.shields.io/badge/version-0.1.0--experimental-orange.svg)](CHANGELOG.md)

> **Status:** Experimental systems-engineering runtime (`v0.1.0-experimental`, Helix 3.4 architecture). Verified on `Qwen3-0.6B`, `Qwen3-1.7B`, and `Qwen3-4B` (`Q4_K_M` GGUF) plus historical `TinyStories` / `SmolLM-135M` checkpoints. Not a production multi-tenant serving engine; see [Known limitations](#known-limitations).

[Quickstart](#quickstart) · [Benchmarks](#verified-benchmarks) · [Models](#supported-models) · [Architecture](#architecture) · [CLI](#cli-reference) · [Security](#security) · [Docs](docs/index.md) · [Commercial & Acquisition](ACQUISITION.md)

---

## Key Capabilities

- **Pure C17 Core (`libbdna.a`, `libbdna.so`, `helix` CLI):** Only runtime link dependency is system `libpcre2-8` (`BSD-3-Clause`), POSIX `pthread`, and `libm`. Zero bundled third-party C source trees.
- **Native GGUF v2/v3 Frontend:** Strict bounds-checked, overflow-checked, read-only `mmap` parser with architecture registry (`qwen3`, `qwen2` metadata) and pre-load RAM feasibility estimator (`helix --model-info`).
- **Quantized Kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q4_1`, `F16`, `BF16`, `F32`):** Scalar references retained for every format; runtime CPUID+XCR0 dispatch to isolated AVX2+FMA and AVX-512F/BW/VL/VNNI translation units.
- **`p16` Repacking Engine:** 64-byte-aligned 16-row interleaved broadcast-`VPDPBUSD` panels (`Q4_K` `+5.56%`, `Q6_K` `+0.95%` overhead) with streamed 32-panel chunking and `madvise(MADV_DONTNEED)` source page release. Tied-embedding models (e.g., `Qwen3-4B`) safely repack a separate `output_p16` head only when `MemAvailable` permits.
- **Dynamic KV-Cache (`F16` / `F32`):** Starts at `min(ctx_size, 256)` tokens and doubles (`256 → 512 → 1024 → 2048 → 4096`) only as sequence length grows — saving **87.5%** initial KV RAM at `ctx=2048` and **93.75%** at `ctx=4096`.
- **Dual Attention Modes:** Standard F16C/AVX2 minimax softmax and tiled (`TILE=64`) online-softmax attention verified to `ctx=4096`.
- **Lossless Adaptive N-Gram Speculative Decoding:** Zero extra model RAM, exact greedy token equivalence vs ordinary Helix, exponential cooldown backoff (`4→8→16→32`).
- **Python `ctypes` Integration:** Lightweight wrapper in `python/bdna/`.

---

## Verified Benchmarks

> **Hardware & Reference:** All measurements below were run on **Intel Core i3-1125G4** (Tiger Lake-LP, 4C/8T, `7.4 GiB` RAM, Fedora Linux 43, GCC `15.3.1`, `powersave` governor, `1.40–2.00 GHz` logged per run) against an out-of-tree prebuilt **`llama-bench` (`llama.cpp` commit `009a11332`, build `8737`)** using the exact same GGUF model files, `f16` KV cache, and thread counts. These results are hardware- and workload-specific; no universal superiority over `llama.cpp` is claimed.

### Same-Session Throughput vs `llama-bench` (`Q4_K_M`, `f16` KV)

| Model | Threads | Test | Helix 3.4 | `llama-bench` (`009a11332`) | Helix / `llama.cpp` | Peak RSS |
|---|---:|---|---:|---:|---:|---:|
| **`Qwen3-0.6B`** (`461.8 MiB`) | 1T | `pp32` / `pp128` / `tg64` | **112.65** / **106.02** / **29.02** tok/s | 57.15 / 59.58 / 18.63 | **1.97×** / **1.78×** / **1.56×** | `429.9 MiB` |
| **`Qwen3-0.6B`** (`461.8 MiB`) | 2T | `pp32` / `pp128` / `tg64` / `tg128` | **218.43** / **212.64** / **44.12** / **41.98** tok/s | 102.05 / 114.41 / 31.84 / 31.25 | **2.14×** / **1.86×** / **1.39×** / **1.34×** | `429.9 MiB` |
| **`Qwen3-0.6B`** (`461.8 MiB`) | 4T | `pp128` / `tg64` / `tg128` | **370.34** / **47.06** / **42.61** tok/s | 180.98 ± 28.09 / 38.70 / 39.71 | **2.05×** / **1.22×** / **1.07×** | `429.8–438.7 MiB` |
| **`Qwen3-1.7B`** (`1223.0 MiB`) | 2T | `pp28` / `pp128` / `tg32` | **53.46** / **76.38** / **15.01** tok/s | 36.56 / 39.84 / 13.11 | **1.46×** / **1.92×** / **1.14×** | `1133.4 MiB` |
| **`Qwen3-1.7B`** (`1223.0 MiB`) | 4T | `pp28` / `pp128` / `tg32` | **87.96** / **145.96** / **18.26** tok/s | 63.83 / 81.60 / 16.77 | **1.38×** / **1.79×** / **1.09×** | `1133.5 MiB` |
| **`Qwen3-4B`** (`2381.6 MiB`, tied) | 4T | `pp28` / `tg32` | **43.24** / **8.34** tok/s | 28.39 / 7.54 | **1.52×** / **1.11×** | `2825.8 MiB` |

- Raw JSON evidence: [helix34_results.json](benchmarks/results/helix34_results.json), [qwen3_1_7b_helix34.json](benchmarks/results/qwen3_1_7b_helix34.json), [qwen3_4b_helix34.json](benchmarks/results/qwen3_4b_helix34.json).
- `Qwen3-0.6B` `--no-repack` (`2T`): `pp32 = 53.05 tok/s`, `tg64 = 26.69 tok/s`, `peak_rss = 412.1 MiB`.
- `Qwen3-0.6B` `4T` `pp512` (`--attn online`, `ctx=1024`): `210.45 / 28.35 tok/s`, `peak_rss = 536.4 MiB`.
- `Qwen3-0.6B` `4T` decode profile (`HELIX_PROFILE=1`, `tg128`, `2918.30 ms`, `45.04 tok/s`): `head=825.56 ms` (`28.3%`), `gu=666.65` (`22.8%`), `qkv=470.60` (`16.1%`), `d=408.34` (`14.0%`), `attn+rope+kv=265.15` (`9.1%`), `o=219.56` (`7.5%`), `silu+q8=37.42` (`1.3%`), `norm+q8=25.02` (`0.9%`).

### Adaptive Speculative Decoding (`Qwen3-0.6B`, `4T`, all exact greedy match)

| Workload | Ordinary | Adaptive (`--spec-adaptive`) | Fixed (`--spec-fixed`) | Accept Rate | Backoffs |
|---|---:|---:|---:|---:|---:|
| `structured_json` | `35.47` tok/s | **`88.12` (`2.48×`)** | `77.51` (`2.19×`) | `55.4%` | `0` |
| `repetitive` | `47.06` tok/s | **`79.49` (`1.69×`)** | `64.51` (`1.37×`) | `56.5%` | `1` |
| `repeated_chat` | `45.15` tok/s | `74.79` (`1.66×`) | **`89.53` (`1.98×`)** | `72.9%` | `1` |
| `source_code` | `43.15` tok/s | `58.89` (`1.36×`) | **`63.28` (`1.47×`)** | `49.5%` | `2` |
| `random_tokens` | `43.03` tok/s | **`49.44` (`1.15×`)** | `46.07` (`1.07×`) | `44.9%` | `0` |
| `natural_prose` | `48.86` tok/s | `45.59` (`0.93×`) | `44.90` (`0.92×`) | `20.0%` | `1` |

### Numerical Validation vs `llama.cpp` (`009a11332`)

- **`Qwen3-0.6B` (100-case suite, [logit_parity_100_helix32.json](benchmarks/results/logit_parity_100_helix32.json)):** `91/100` exact top-1 agreement, cosine min/med/mean `0.989119 / 0.998316 / 0.998020`, mean top-5 overlap `4.59/5`. All `9/9` mismatches are strict top-1/top-2 swaps (`ref_margin = 0.004–0.315`) caused by discrete `Q8_K` rounding steps amplifying across 28 layers (`avx2-f32` `online vs standard` agrees to `1.4e-5–2.5e-5`; see [numerical_parity_helix33.md](docs/research/numerical_parity_helix33.md)).
- **`Qwen3-1.7B` (`TOK28`):** `785/785` exact top-1, `cos = 0.99379`, `top5 = 4/5`.
- **`Qwen3-4B` (`TOK28`):** `785/785` exact top-1, `cos = 0.99486`, **`top5 = 5/5`**.
- **Thread & batch invariance:** `48/48` irregular token counts (`L=1..65` across `1T/2T/3T/4T`) match `1T` with `max_diff = 0.0`.

---

## Supported Models & Formats

| Model / Format | Status | Notes |
|---|---|---|
| `Qwen3-0.6B-Q4_K_M` (`GGUF v3`) | **Verified** | `17/17` CTest, `9/9` robustness, `48/48` concurrency, `100`-case parity |
| `Qwen3-1.7B-Q4_K_M` (`GGUF v3`) | **Verified** | `1.13 GiB` peak RSS, `6/6` `2T/4T` benchmark wins vs `llama-bench` |
| `Qwen3-4B-Q4_K_M` (`GGUF v3`, tied) | **Verified** | `2.83 GiB` peak RSS, tied `output_p16` verified, `top5 = 5/5` |
| `Qwen3-8B-Q4_K_M` | Not verified | Not downloaded/tested on 8 GB host |
| `qwen2` (`Qwen2.5`) | Structural | Metadata parsed; QKV `.bias` rejected explicitly |
| `TinyStories` / `SmolLM-135M` | Legacy verified | Safetensors / BDM1 / BDQ8 paths preserved |
| GPU (CUDA / Metal) | Not implemented | Stub CMake options only |

See [docs/helix34_model_compatibility.md](docs/helix34_model_compatibility.md) and [docs/quantization/format_support.md](docs/quantization/format_support.md).

---

## Architecture

```mermaid
flowchart TD
    A["GGUF v2/v3 Model (mmap, read-only)"] --> B["Strict GGUF Parser (src/gguf/gguf.c)"]
    B --> C["Architecture Registry (qwen3 / qwen2 metadata)"]
    C --> D["Memory Estimator + OS MemAvailable Guard"]
    D --> E["Dynamic KV-Cache (256 -> 512 -> 1024 -> ... -> ctx_max)"]
    B --> F{"p16 Repack Engine (streamed + MADV_DONTNEED)"}
    F -- "AVX-512 VNNI" --> G["64B-Aligned 16-Row Panels (Q4_K / Q6_K)"]
    F -- "--no-repack / low RAM" --> H["Direct mmap K-quant blocks"]
    G --> I["Runtime CPUID + XCR0 Dispatch (scalar / AVX2 / VNNI)"]
    H --> I
    I --> J["Decode GEMV / Prefill Tiled GEMM"]
    J --> K["Standard or Online Attention (TILE=64, F16/F32 KV)"]
    K --> L["Sampler / Adaptive Lossless N-Gram Speculative Verifier"]
```

Deep dives: [Helix 3.4 Architecture](docs/helix34_architecture.md) · [Kernel Dispatch](docs/performance/kernel_dispatch.md) · [Memory Analysis](docs/helix34_memory_analysis.md) · [Competitive Landscape](docs/research/competitive_landscape.md).

---

## Hardware & Build Requirements

- **OS:** Linux x86-64 (primary tested platform: Fedora 43; portable scalar fallback retained).
- **Compiler:** C17 compiler (GCC 15.3.1 / Clang tested).
- **Build tools:** CMake 3.16+, POSIX threads, `libm`.
- **Required library:** PCRE2 8-bit dev files (`pcre2-devel` on Fedora/RHEL, `libpcre2-dev` on Debian/Ubuntu).
- **RAM:** ~`512 MiB` (`0.6B`), ~`1.5 GiB` (`1.7B`), ~`3.2 GiB` (`4B`).

---

## Quickstart

### 1. Build and test

```bash
git clone https://github.com/Sanjay-Program/Helix-Runtime.git
cd Helix-Runtime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure --parallel 1
```

### 2. Download a pretrained GGUF model (outside Git; `models/` is gitignored)

```bash
mkdir -p models/qwen3-0.6b
curl -fL -o models/qwen3-0.6b/model.gguf \
  "https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/resolve/60b85c0e3d8f/Qwen_Qwen3-0.6B-Q4_K_M.gguf"
```

*Model SHA-256 values and alternate sizes (`Qwen3-1.7B`, `Qwen3-4B`) are documented in [docs/legal/DEPENDENCY_INVENTORY.md](docs/legal/DEPENDENCY_INVENTORY.md). Model weights are governed by their own upstream licenses (e.g., Apache-2.0 for Qwen3), separate from Helix Runtime's MIT license.*

### 3. Inspect model compatibility and host RAM feasibility

```bash
./build/helix --model-info models/qwen3-0.6b/model.gguf
```

### 4. Run inference

```bash
./build/helix run models/qwen3-0.6b/model.gguf \
  --prompt "Explain CPU cache in three sentences." \
  --threads 4 \
  --ctx-size 2048 \
  --max-tokens 128 \
  --verbose
```

### 5. Interactive chat & speculative decoding

```bash
./build/helix chat models/qwen3-0.6b/model.gguf --threads 4 --ctx-size 2048

./build/helix run models/qwen3-0.6b/model.gguf \
  --prompt "Write a Python function to add and subtract two vectors." \
  --threads 4 --ctx-size 2048 --max-tokens 128 --spec-ngram --verbose
```

### 6. Reproduce benchmarks

```bash
python3 benchmarks/run_helix34_bench.py
python3 tests/test_helix31_robust.py
python3 tests/test_helix33_concurrency.py
```

---

## CLI Reference

| Command / Flag | Description |
|---|---|
| `helix info` | Print runtime version, SIMD flags, active quant mode, supported types |
| `helix inspect MODEL` / `--model-info MODEL` | Inspect GGUF metadata, tensor support, and host `MemAvailable` feasibility |
| `helix run MODEL [opts]` | Run single-prompt inference |
| `helix chat MODEL [opts]` | Interactive multi-turn chat (`/reset`, `/exit`) |
| `helix benchmark MODEL` / `--benchmark MODEL` | Token-ID benchmark mode with timing & RSS/PSS/USS/anon/file output |
| `--threads N` | Worker thread count (default: `2`) |
| `--ctx-size N` | Max KV-cache context size (default: `2048`; allocates dynamically from `256`) |
| `--batch-size N` | Prefill chunk size (default: `32`, max: `64`) |
| `--kv-type f16\|f32` | KV-cache precision (default: `f16`) |
| `--attn standard\|online` | Attention algorithm (`online` uses `TILE=64` online softmax) |
| `--kernel auto\|scalar\|avx2-f32\|avx2-i8\|vnni` | Force execution kernel mode (fails if unsupported on CPU) |
| `--no-repack` / `--repack` | Disable/enable `p16` repacking |
| `--spec-ngram`, `--spec-adaptive`, `--spec-fixed` | Optional lossless n-gram speculative decoding |
| `--memory-limit-mb N` | Refuse to load if estimated footprint exceeds `N` MiB |
| `--verbose` | Print load, TTFT, prefill/decode throughput, and memory breakdown |

---

## Security & Known Limitations

- **Security:** See [SECURITY.md](SECURITY.md) and [docs/security/threat-model.md](docs/security/threat-model.md). Do not expose credentials or open public issues for security vulnerabilities.
- **Known limitations:**
  - Single-host CPU inference only (no GPU backend, no distributed inference, no HTTP serving layer).
  - `qwen2` QKV `.bias` tensors are not yet implemented (rejected explicitly).
  - `natural_prose` adaptive speculation can still dip slightly (`0.93×` on `Qwen3-0.6B`).
  - No fuzzing campaign, ASan/TSan/UBSan CI coverage on this local host, or Windows/macOS ARM verification yet.
  - `Qwen3-8B` has not been tested on the 8 GB development laptop.

---

## License, IP & Attribution

- **License:** [MIT License](LICENSE) (`Copyright (c) 2026 BehaviorDNA`).
- **Third-party notices & SBOM:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [NOTICE](NOTICE), [COPYRIGHT](COPYRIGHT), [docs/legal/SBOM.spdx.json](docs/legal/SBOM.spdx.json), [REUSE.toml](REUSE.toml).
- **Legal & IP docs:** [Licensing](docs/legal/LICENSING.md) · [IP Ownership](docs/legal/IP_OWNERSHIP.md) · [Dependencies](docs/legal/DEPENDENCY_INVENTORY.md) · [Contributor Policy](docs/legal/CONTRIBUTOR_POLICY.md) · [Trademark Policy](docs/legal/TRADEMARK_POLICY.md).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Commercial & Acquisition Enquiries

For commercial licensing, custom CPU kernel development, technical due diligence, or acquisition discussions, see [ACQUISITION.md](ACQUISITION.md) and [docs/business/acquisition-overview.md](docs/business/acquisition-overview.md).  
Public contact placeholder: `business@example.com` *(replace with owner's verified business address)* · GitHub: [@Sanjay-Program](https://github.com/Sanjay-Program).

## Citation

See [CITATION.cff](CITATION.cff).

```bibtex
@software{murugadoss2026helix,
  author  = {Murugadoss, Sanjay},
  title   = {Helix Runtime (BDNA): Native C17 CPU Inference Runtime for Quantized LLMs},
  version = {0.1.0-experimental},
  year    = {2026},
  url     = {https://github.com/Sanjay-Program/Helix-Runtime},
  license = {MIT}
}
```
