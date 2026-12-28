# Third-Party Notices

Helix Runtime (BDNA) contains **no bundled third-party C source directories**.
This document lists runtime-linked system libraries, optional build/test tools,
external benchmark references, and model formats referenced by the project.

## 1. Linked Runtime Dependencies (Not Bundled)

| Component | Version (Audit Host) | License | Integration | Redistribution Notes |
|---|---|---|---|---|
| **PCRE2 (`libpcre2-8`)** | `10.47` (Fedora 43) | `BSD-3-Clause` | Dynamically/system linked for HF tokenizer regex | Retain BSD-3-Clause notice if redistributing binary bundles containing PCRE2 |
| **POSIX Threads (`pthread`)** | OS libc | OS license (e.g. `LGPL-2.1-or-later` glibc) | System linked | Standard OS runtime library |
| **Math Library (`libm`)** | OS libc | OS license (e.g. `LGPL-2.1-or-later` glibc) | System linked | Standard OS runtime library |
| **OpenMP** *(optional, default `OFF`)* | Compiler runtime | Compiler runtime license (e.g. GCC Runtime Exception) | Disabled by default (`-DBDNA_USE_OPENMP=OFF`) | Check runtime exception if enabled for distribution |

## 2. External Test & Benchmark References (Not Linked, Not Bundled)

| Component | Version / Commit | Source | License | Role |
|---|---|---|---|---|
| **llama.cpp / GGML** | `009a11332` (build `8737`) | https://github.com/ggml-org/llama.cpp | `MIT` | Out-of-tree reference binary (`llama-bench`, `libllama.so`) for independent parity/perf tests only |
| **Python 3** | Host Python 3.x | https://www.python.org/ | `PSF-2.0` | Optional test/benchmark harness and `ctypes` wrapper |
| **PyTorch / Transformers / safetensors** | Optional user-installed | https://pytorch.org/ / Hugging Face | `BSD-3-Clause` / `Apache-2.0` | Optional external parity testing only |

## 3. Model File Format Specifications & External Weights (Not Redistributed)

- **GGUF v2/v3 & K-quant block layouts (`Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`):** Implemented independently in `src/gguf/` from the public GGUF/GGML binary format specifications (GGML is MIT-licensed).
- **Qwen3-0.6B / Qwen3-1.7B / Qwen3-4B weights:** Downloaded separately by users outside Git (gitignored under `models/`). Model weights carry their own upstream licenses (typically **Apache-2.0** for official Qwen3 checkpoints — verify each model card before commercial redistribution). The model license is **separate** from Helix Runtime's MIT license.
- **TinyStories / SmolLM-135M checkpoints:** External test fixtures only; verify upstream Hugging Face model cards prior to any redistribution.

See `THIRD_PARTY_LICENSES/` and [docs/legal/DEPENDENCY_INVENTORY.md](docs/legal/DEPENDENCY_INVENTORY.md).
