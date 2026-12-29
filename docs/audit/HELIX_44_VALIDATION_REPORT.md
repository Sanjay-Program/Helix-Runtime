# Helix Runtime 4.4 — Validation Report

**Date:** 2026-12-29  
**Version:** `4.4.0-alpha.1` (`HELIX_ABI_VERSION=1`)  
**Base Commit:** `main` @ `827fcab` *(uncommitted working tree; no commit, push, merge, tag, or release performed)*  
**Host:** `11th Gen Intel(R) Core(TM) i3-1125G4` + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared heap, Fedora Linux 43, `7.4 GiB` RAM)

## 1. Backend Status Breakdown

| Backend | Implemented | Compiled | Unit-Tested | Tested on Actual Hardware | Notes |
|---|---|---|---|---|---|
| **CPU (`avx512-vnni` / `avx2` / `scalar`)** | **Yes** | **Yes** | **Yes** | **Yes** (`i3-1125G4`) | Primary end-to-end LLM engine (Qwen3 + `p16` + continuous batching) |
| **Vulkan (`dlopen libvulkan.so.1`)** | **Yes** | **Yes** | **Yes** | **Yes** (`Intel UHD GT2`) | Real SPIR-V 1.3 `gemm_f32` (`30.62 GFLOP/s` at `512³`) + `silu_mul_f32` |
| **Intel GPU (`intel`)** | Delegates to Vulkan ANV | **Yes** | **Yes** | Via Vulkan ANV | Avoids redundant Level Zero stack |
| **NVIDIA CUDA (`cuda`)** | Probe scaffold | Optional flag | Guard tested | **NOT TESTED** | Cleanly returns `HELIX_ERR_UNSUPPORTED` |
| **AMD ROCm (`rocm`)** | Probe scaffold | Optional flag | Guard tested | **NOT TESTED** | Cleanly returns `HELIX_ERR_UNSUPPORTED` |

## 2. Verification Results

- **CMake Release build (`-j2`):** zero warnings across all Helix 4.4 backend, CLI, and test files (fixed 2 `-Wformat-truncation` notes in `vulkan_backend.c`).
- **CTest:** **`23/23` passed (`2.76 s`)** — includes new `backends` test running real Vulkan compute shaders on `Intel(R) UHD Graphics (TGL GT2)`.
- **Vulkan GPU Numerical Parity (`tests/test_backends.c`):**
  - Buffer upload/download round-trip: `max_err = 0.00`
  - `gemm_f32` (`64×128×128`): `max_err = 1.86e-07`
  - `gemm_f32` (`256×256×256`): `max_err = 2.21e-06`
  - `gemm_f32` (`512×512×512`): `max_err = 4.96e-07` (**`30.62 GFLOP/s`**, `8.766 ms` vs scalar F32 `330.216 ms`)
  - `silu_mul_f32` (`N=8192`): `max_err = 7.15e-07`
- **Unsupported backend guard:** `helix run qwen3:0.6b --backend cuda` exits `1` with actionable error message.
- **Hardware CLI:** `helix hardware --details` and `helix backend list` verified reporting exact real CPU/GPU/heap data.
- **Continuous batching regression:** preserved untouched (`22/22` prior CTests + `backends`).

## 3. Known Limitations / Not Implemented

1. **Full quantized Qwen3 transformer GPU offload:** `qwen3.c` continues to execute `Q4_K`/`Q6_K` layers on the optimized CPU `p16` AVX-512 VNNI continuous-batching engine; native quantized `Q4_K`/`Q6_K` Vulkan shaders, GPU-resident KV cache, and GPU attention are future milestones.
2. **CUDA / ROCm kernels:** Optional probe scaffolds only; no NVIDIA or AMD GPU hardware available locally.
3. **Energy & GPU utilization telemetry:** Not measured locally.
4. **Sanitizers (`ASan`/`UBSan`/`TSan`/`valgrind`):** Not installed on Fedora 43 dev host.
