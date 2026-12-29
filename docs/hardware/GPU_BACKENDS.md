# Helix Runtime 4.4 — GPU Backends

## Architecture (`src/backend/`)

```text
src/backend/
├── backend.h              # Unified device info, capabilities, buffer & compute API
├── backend_detect.c       # Runtime hardware discovery
├── backend_registry.c     # Priority/memory-based auto selection & dispatch
├── cpu/cpu_backend.c      # Primary C17 backend (AVX-512 VNNI / AVX2 / scalar)
├── vulkan/
│   ├── gen_spirv.py       # Pure-Python SPIR-V 1.3 compute shader emitter
│   ├── helix_vk_shaders.h # Generated SPIR-V binaries (gemm_f32, silu_mul_f32)
│   └── vulkan_backend.c   # Runtime dlopen("libvulkan.so.1") compute engine
├── intel/intel_backend.c  # Delegates to Mesa ANV Vulkan (no redundant Level Zero)
├── cuda/cuda_backend.c    # Optional -DHELIX_ENABLE_CUDA=ON probe scaffold
└── rocm/rocm_backend.c    # Optional -DHELIX_ENABLE_ROCM=ON probe scaffold
```

## Build Configuration

Normal CPU-only builds require **zero** GPU SDKs or headers:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

Optional explicit flags:
- `-DHELIX_ENABLE_VULKAN=ON|OFF` (default `ON`; uses runtime `dlopen("libvulkan.so.1")`, no `vulkan-headers` needed)
- `-DHELIX_ENABLE_CUDA=OFF` (NVIDIA CUDA hosts only)
- `-DHELIX_ENABLE_ROCM=OFF` (AMD ROCm hosts only)
- `-DHELIX_ENABLE_INTEL_GPU=ON` (Intel GPU alias mapping to Mesa ANV Vulkan)

## Why Runtime `dlopen` Vulkan?

- Zero compile-time SDK bloat on `8 GB` laptops or minimal containers.
- Clean CPU fallback if `libvulkan.so.1` or a compute ICD is missing.
- Real SPIR-V 1.3 compute shader execution verified directly on `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`).

## Current Scope Honesty

- **Executed on real GPU hardware:** Vulkan `gemm_f32` and fused `silu_mul_f32` compute kernels on `Intel(R) UHD Graphics (TGL GT2)`.
- **Not yet offloaded inside `qwen3.c`:** Full quantized `Q4_K`/`Q6_K` transformer layers, RoPE, attention, and KV-cache remain on the optimized CPU `p16` AVX-512 VNNI continuous-batching engine.
- **Not implemented / not tested on hardware:** CUDA kernels, ROCm kernels, Intel Level Zero / oneAPI SYCL, ARM64 NEON/SVE.
