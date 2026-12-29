# Helix Runtime 4.5 — Hardware Support Matrix

**Audit Date:** 2026-12-29  
**Development Host:** Fedora Linux 43, kernel `7.3.6-100.fc43.x86_64`

## 1. Discovered Host Hardware

| Component | Actual Reported Value | Notes |
|---|---|---|
| **CPU** | `11th Gen Intel(R) Core(TM) i3-1125G4 @ 2.00GHz` | 4 cores / 8 threads, NUMA node 0 |
| **CPU SIMD** | `AVX2`, `FMA`, `F16C`, `AVX-512F/DQ/BW/VL/VNNI/IFMA/VBMI` | Runtime CPUID + XCR0 guarded |
| **Integrated GPU** | `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, rev `01`) | Kernel driver `i915`, `/dev/dri/renderD128` (`rw-rw-rw-`) |
| **Vulkan Driver** | Mesa `25.3.6` (`libvulkan_intel.so`, ANV) | Instance `1.4.341`, Device API `1.4.328` |
| **Vulkan GPU Heap** | `5.54 GiB` (`5,952,820,224` bytes) | Shared host memory (not dedicated VRAM) |
| **Software Vulkan** | `llvmpipe (LLVM 21.1.8, 256 bits)` | API `1.4.328` (CPU fallback ICD) |
| **System RAM** | `7.4 GiB` total (`2.6 GiB` available at audit) | Swap: `7.4 GiB` |
| **Disk** | `7.6 GiB` free on `/` (`99%` used), `3.7 GiB` on `/tmp` | No heavyweight SDKs installed |

## 2. Installed Toolchains & SDKs

| Tool / Library | Present Locally? | Details |
|---|---|---|
| `gcc` / `cmake` / `make` / `clang` | **Yes** | Release builds verified |
| `libvulkan.so.1` (runtime loader) | **Yes** | `/usr/lib64/libvulkan.so.1.4.341` (used via `dlopen`) |
| `vulkan/vulkan.h` (`vulkan-loader-devel`) | No | Not needed thanks to `dlopen` ABI loader |
| `glslc` / `glslangValidator` / `spirv-as` | No | SPIR-V shaders generated via `gen_spirv.py` |
| `libOpenCL.so.1` | Yes (runtime only) | No `CL/cl.h` headers or `clinfo` |
| `libze_loader` (Intel Level Zero) | No | Not installed |
| `nvidia-smi` / `nvcc` (CUDA) | No | No NVIDIA GPU |
| `rocminfo` (AMD ROCm) | No (`hipcc` present) | No AMD GPU detected |
| `icx` (Intel oneAPI) | No | Not installed |

## 3. Backend Support Status Matrix

| Backend | Implemented | Compiled | Unit-Tested | Tested on Actual Hardware | Notes |
|---|---|---|---|---|---|
| **CPU (`scalar` / `avx2` / `avx512-vnni`)** | **Yes** | **Yes** | **Yes** | **Yes** (`i3-1125G4`) | Primary verified backend; `Q4_K`/`Q6_K` `p16` + continuous batching |
| **Vulkan Compute (`dlopen`)** | **Yes** | **Yes** | **Yes** | **Yes** (`Intel UHD GT2`, Mesa `25.3.6`) | Real SPIR-V `gemm_f32`, `silu_mul_f32`, and quantized `q4k_matmul`/`q6k_matmul`/`q8_0_matmul` executed end-to-end on `Qwen3-0.6B-Q4_K_M` (`1,576` GPU ops, `0` fallbacks; see [HELIX_45_VALIDATION_REPORT.md](../audit/HELIX_45_VALIDATION_REPORT.md)) |
| **Intel GPU (`intel`)** | Delegates to Vulkan ANV | **Yes** | **Yes** | Via Vulkan ANV | Avoids redundant Level Zero stack; no Level Zero runtime installed |
| **NVIDIA CUDA (`cuda`)** | Scaffold / probe | Optional flag | No | **NOT TESTED** | No NVIDIA GPU or CUDA SDK |
| **AMD ROCm (`rocm`)** | Scaffold / probe | Optional flag | No | **NOT TESTED** | No AMD GPU or `rocminfo` |
| **ARM64 NEON / SVE** | Runtime detect only | No | No | **NOT TESTED** | No ARM64 hardware |
