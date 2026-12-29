# Helix Runtime 5.2 — GPU Baseline & Toolchain Audit (Phase 0)

**Date:** 2026-12-29  
**Starting `HEAD`:** `e16626dbd5b0909924f744b0e32a17380168ccde` (`main`, `ahead 16`, clean)  
**Physical GPU Present:** `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, `i915`, Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host RAM, `0 MiB` dedicated VRAM)

## 1. Installed GPU Toolchains & Profilers

| Tool / Interface | Present? | Detail |
|---|---|---|
| `nvcc` / `nvidia-smi` / `nsys` / `ncu` | **No** | No NVIDIA GPU or CUDA Toolkit installed |
| `libvulkan.so.1` (ANV `1.4.328`) | **Yes** | Physically tested on Intel UHD GT2 |
| `/usr/bin/hipcc` | Yes (no AMD GPU) | No `rocminfo`, no AMD GPU present |
| `icx` / Intel Level Zero | **No** | Not installed |
| Intel RAPL (`energy_uj`) | Exists (`Permission denied`) | Non-root user cannot read hardware Joules — **energy/watt NOT MEASURABLE locally** |

## 2. Current Verified Execution Baseline (Helix 5.1)

| Metric | Value | Notes |
|---|---:|---|
| **Vulkan `Qwen3-0.6B-Q4_K_M` decode (`tg`)** | **`8.44 tok/s`** | `3.56×` vs Helix 4.5 (`2.37 tok/s`) |
| **Vulkan `Qwen3-0.6B-Q4_K_M` prefill (`pp`)** | **`36.37 tok/s`** | `disp=1459.8 ms`, `xfer=8.0 ms` |
| **Vulkan submits / fences per token** | **`85`** | `28 × 3 + 1` (down from `197` in Helix 4.5) |
| **Hybrid lazy-upload RSS** | **`487.5 MiB`** | `pp=379.76 tok/s`, `tg=44.63 tok/s`, `cos=1.000000` |
| **CPU baseline (`4T AVX-512 VNNI p16`)** | `146–389 PP / 40–61 TG` | Primary fastest backend on `i3-1125G4` |
| **CTest / Server / Robust / E2E / Audit** | `33/33` / `9/9` / `9/9` / `11/11` / `pass=8 warn=0` | Zero warnings |

## 3. Helix 5.2 Action Plan

1. **Phases 1–3 (NVIDIA CUDA Implementation — unvalidated on this host):** Write genuine native CUDA runtime backend (`src/backend/cuda/cuda_backend.c`, `helix_cuda_kernels.cu`, `cuda_backend_internal.h`) supporting Ampere/Ada/Hopper/Blackwell capability detection, pinned host memory, streams, event timing, CUDA Graph capture/replay, warp-cooperative `Q4_K`/`Q6_K` & FP16/F32 kernels, `cuBLAS` hook, and device-loss fallback; wire optional `HELIX_ENABLE_CUDA` in `CMakeLists.txt` (default `OFF`, zero impact on CPU/Vulkan builds); add reproducible `scripts/bench_nvidia_cuda.sh`.
2. **Phase 9 (Real Physical Intel UHD GT2 Hardware Win):** Add **`helix_vk_rmsnorm_qkv_chain()`** (`rmsnorm(x, attn_norm) -> VkMemoryBarrier -> {Q, K, V}` in **1 submit**) and **`helix_vk_rmsnorm_ffn_chain()`** (`rmsnorm(x, ffn_norm) -> barrier -> {gate, up} -> barrier -> silu_mul -> barrier -> down` in **1 submit**), eliminating ALL CPU RMSNorm round-trips on `BDNA_GPU_VULKAN` and benchmarking on real Intel UHD GT2!
3. **Phases 10–12:** Full regression verification + all 5 required Helix 5.2 documents.
