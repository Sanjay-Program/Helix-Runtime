# Dependency Inventory

Last audited: 2026-12-28 (`main` @ `7304449`, Fedora Linux 43).

| Name | Version / Commit | Source URL | SPDX License | Usage | Bundled? | Attribution Required? | Redistribution Conditions |
|---|---|---|---|---|---|---|---|
| `libpcre2-8` (PCRE2) | `10.47` (audit host) | https://github.com/PCRE2Project/pcre2 | `BSD-3-Clause` | Runtime-linked (HF tokenizer regex) | No | Yes (if binary bundled) | Retain copyright & BSD-3-Clause notice |
| POSIX `pthread` (`Threads::Threads`) | OS libc | System | OS libc license (`LGPL-2.1-or-later` on glibc) | Runtime-linked | No | Standard OS runtime | Dynamic link to system libc |
| `libm` | OS libc | System | OS libc license (`LGPL-2.1-or-later` on glibc) | Runtime-linked | No | Standard OS runtime | Dynamic link to system libc |
| OpenMP *(optional, `OFF`)* | Compiler runtime | Compiler | Compiler runtime license (e.g., `GCC-exception-3.1`) | Optional (`-DBDNA_USE_OPENMP=ON`) | No | If enabled & redistributed | Verify compiler exception |
| CMake | `3.31.11` | https://cmake.org/ | `BSD-3-Clause` | Build tool only | No | No | Not distributed |
| GCC / Clang | `15.3.1` / system | https://gcc.gnu.org/ / https://llvm.org/ | `GPL-3.0-or-later WITH GCC-exception-3.1` / `Apache-2.0 WITH LLVM-exception` | Build tool only | No | No | Not distributed |
| `llama.cpp` / GGML | `009a11332` (build `8737`) | https://github.com/ggml-org/llama.cpp | `MIT` | **Test/benchmark reference only** (out-of-tree) | No | Reference notice | Never linked or shipped |
| Python 3 | `3.x` (host `3.14`) | https://www.python.org/ | `PSF-2.0` | Test/benchmark harness & `ctypes` wrapper | No | No | Not shipped |
| PyTorch / Transformers / `safetensors` | Optional | https://pytorch.org/ / Hugging Face | `BSD-3-Clause` / `Apache-2.0` | Optional parity test only | No | No | Not shipped |

## External Pretrained Model Weights (Not Dependencies, Not Redistributed)

| Model | GGUF Source | Quant | SHA-256 | Upstream Model License |
|---|---|---|---|---|
| `Qwen3-0.6B` | `bartowski/Qwen_Qwen3-0.6B-GGUF` (`60b85c0e3d8f`) | `Q4_K_M` | `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14` | Check upstream `Qwen/Qwen3-0.6B` card (Apache-2.0) |
| `Qwen3-1.7B` | `bartowski/Qwen_Qwen3-1.7B-GGUF` (`dcb19155b962`) | `Q4_K_M` | `72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb` | Check upstream `Qwen/Qwen3-1.7B` card (Apache-2.0) |
| `Qwen3-4B` | `bartowski/Qwen_Qwen3-4B-GGUF` (`cb76885dc66d`) | `Q4_K_M` | `fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3` | Check upstream `Qwen/Qwen3-4B` card (Apache-2.0) |

See [SBOM.spdx.json](SBOM.spdx.json).
