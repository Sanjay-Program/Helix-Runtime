# Helix Runtime 5.0 — GPU Execution Engine (Milestone B)

## 1. Portable Vulkan Compute Engine (`src/backend/vulkan/`)

Helix loads `libvulkan.so.1` dynamically via `dlopen()` with **zero compile-time Vulkan SDK or `glslc` dependency**. CPU-only builds compile and run everywhere without GPU headers.

### Milestone B Infrastructure Added
- **Cooperative 32-Thread Coalesced Quantized SPIR-V 1.3 Shaders** (`src/backend/vulkan/gen_spirv.py` → `src/backend/vulkan/helix_vk_shaders.h`):
  - `helix_spv_q4k_matmul` (`5,192 B`, down from `9,068 B`): `local_size = (32,1,1)`, `dispatch = (rows, n_tok, 1)`. Thread `tid` owns `qs` word `tid` across every 256-element block (`100%` coalesced 128-byte burst read), single `UnpackHalf2x16` for `(d, dmin)`, factored scale/min accumulation, one workgroup barrier per output element.
  - `helix_spv_q6k_matmul` (`7,704 B`, down from `8,036 B`): `local_size = (32,1,1)`, `dispatch = (rows, n_tok, 1)`. Thread `tid` handles `l = tid` across both unrolled halves with safe byte reads (odd `210`-byte blocks are 2-byte aligned), hoisting scale selection per half-warp, one barrier per output element.
  - `helix_spv_q8_0_matmul` (`2,660 B`), `helix_spv_gemm_f32` (`1,488 B`), `helix_spv_silu_mul_f32` (`940 B`).
- **Pipeline Cache (`VkPipelineCache`)**: created once per Vulkan context and passed to every `vkCreateComputePipelines()` call (`vulkan_backend.c`).
- **Device-Loss Guard**: tracks `VK_ERROR_DEVICE_LOST` (`-4`) in `vk_state_t.dev_lost` and immediately returns `HELIX_ERR_IO` so callers fall back safely to CPU without hanging.
- **Multi-Device Enumeration**: `helix_vk_device_count()` reports the actual count of compute-capable Vulkan physical devices (`2` on host: `Intel UHD GT2` + `llvmpipe` software ICD).
- **Persistent Buffers & Scratch Reuse**: layer weights upload once (`372.4 MiB` for `Qwen3-0.6B-Q4_K_M`); activation/output buffers (`x_buf`, `y_buf`), descriptor set, command buffer, and fence are reused across dispatches.

## 2. Other GPU Backend Status (Honest Classification)

| Backend | Directory | Status | Notes |
|---|---|---|---|
| **CPU (`scalar` / `avx2` / `avx512-vnni`)** | `src/backend/cpu/`, `src/gguf/qwen_quant*.c` | **Hardware-verified** (`i3-1125G4`) | Primary fastest backend on host |
| **Vulkan (`dlopen`)** | `src/backend/vulkan/` | **Hardware-verified** (`Intel UHD GT2`, Mesa `25.3.6`) | Cooperative `Q4_K`/`Q6_K`, `Q8_0`, `gemm_f32`, `silu_mul_f32` |
| **Intel GPU (`intel`)** | `src/backend/intel/` | Delegates to Vulkan ANV | Avoids redundant Level Zero dependency (not installed on host) |
| **NVIDIA CUDA (`cuda`)** | `src/backend/cuda/` | Probe only (**NOT TESTED**) | Optional future build requiring CUDA Toolkit + cuBLAS/cuBLASLt/CUTLASS + NVIDIA GPU |
| **AMD HIP/ROCm (`rocm`)** | `src/backend/rocm/` | Probe only (**NOT TESTED**) | Optional future build requiring ROCm/hipBLASLt + supported AMD GPU |
| **Apple Metal** | Not present on Linux | **PLANNED (macOS only)** | Isolated future backend interface; not implemented on Linux |

No fake CUDA, ROCm, or Metal execution paths exist in Helix.
