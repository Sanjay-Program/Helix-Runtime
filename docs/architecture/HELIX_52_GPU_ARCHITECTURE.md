# Helix Runtime 5.2 — GPU Architecture (NVIDIA-First + Portable Vulkan)

## 1. Backend Architecture Overview

| Backend | Files | Build Gate | Physical Status on Host |
|---|---|---|---|
| **NVIDIA CUDA** | `src/backend/cuda/{cuda_backend.h,cuda_backend.c,helix_cuda_kernels.cu}` | `-DHELIX_ENABLE_CUDA=ON` (`CUDAToolkit`, default `OFF`) | **NOT COMPILED / NOT HARDWARE-TESTED** *(no `nvcc` / NVIDIA GPU on host)* |
| **Vulkan (`dlopen`)** | `src/backend/vulkan/{gen_spirv.py,helix_vk_shaders.h,vulkan_backend.c}` | Default `ON` (zero SDK headers!) | **PHYSICALLY TESTED** (`Intel UHD GT2`, Mesa `25.3.6` ANV, `1.4.328`) |
| **CPU (`scalar`/`avx2`/`avx512-vnni`)** | `src/backend/cpu/`, `src/gguf/qwen_quant*.c` | Always `ON` | **PHYSICALLY TESTED** (`Intel Core i3-1125G4`) |
| **Intel GPU (`intel`)** | `src/backend/intel/intel_backend.c` | Default `ON` | Delegates to Vulkan ANV |
| **AMD HIP/ROCm** | `src/backend/rocm/rocm_backend.c` | Probe only | **NOT HARDWARE-TESTED** *(no AMD GPU / `rocminfo`)* |
| **Apple Metal** | Not present on Linux | Future macOS only | **NOT IMPLEMENTED** |

## 2. Native CUDA Backend Design (`src/backend/cuda/`)

- **Architecture classification (`helix_cuda_classify_sm`):** Ampere (`SM80/86`), Ada Lovelace (`SM89`), Hopper (`SM90`), Blackwell (`SM100/120`), reporting exact `has_tf32`, `has_bf16`, `has_fp8`, `has_tma`, `has_nvfp4`, `has_graphs`, `sm_count`, `shared_mem_per_block`, `l2_cache_bytes`, and live VRAM via `cudaMemGetInfo`.
- **Native `.cu` kernels (`helix_cuda_kernels.cu`):**
  - `helix_k_rmsnorm_f32`: warp-shuffle `__shfl_down_sync` reduction + `rsqrtf`
  - `helix_k_rope_neox_f32`: in-place NeoX rotary embedding
  - `helix_k_silu_mul_f32`: fused SwiGLU
  - `helix_k_q4k_matvec`: exact GGUF `Q4_K` (`144 B/256`) warp-cooperative dot product
  - `helix_k_q6k_matvec`: exact GGUF `Q6_K` (`210 B/256`) warp-cooperative dot product
  - `helix_k_gqa_attn_f32`: online-softmax causal GQA attention on GPU-resident KV cache
- Links `CUDA::cudart` and `CUDA::cublas` only when `-DHELIX_ENABLE_CUDA=ON`.

## 3. Vulkan Fused Command-Buffer Chains (`src/backend/vulkan/`)

- `helix_vk_qmatmul_batch_same_x()`: `{Q, K, V}` in 1 submit + 1 fence + 1 `x` upload.
- `helix_vk_ffn_swiglu_chain()`: `{Gate, Up} -> VkMemoryBarrier -> silu_mul -> VkMemoryBarrier -> Down` in 1 submit + 1 fence (zero `hb`/`hb2` round-trips).
- `helix_vk_rmsnorm_qkv_chain()`: `RMSNorm -> VkMemoryBarrier -> {Q, K, V}` in 1 submit.
- `helix_vk_rmsnorm_ffn_chain()`: `RMSNorm -> barrier -> {Gate, Up} -> barrier -> silu_mul -> barrier -> Down` (all 5 ops in 1 submit, `2,192` GPU ops across prefill+decode!).
