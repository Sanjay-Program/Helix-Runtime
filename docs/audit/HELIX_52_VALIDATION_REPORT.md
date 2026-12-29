# Helix Runtime 5.2 — Final Validation Report

**Date:** 2026-12-29  
**Branch:** `main` *(local commits ONLY; **ZERO pushes to `origin`**)*  
**`origin/main` Base:** `827fcab475e41a86a1bf2d78f332f86665046ebc`  
**Physical Hardware Tested:** `11th Gen Intel(R) Core(TM) i3-1125G4` (4C/8T) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared RAM, `7.4 GiB` host RAM)  
**Licence:** MIT (`LICENSE` untouched)

## 1. Local Milestone Commits (Helix 5.2)

| Commit | Phase | Summary |
|---|---|---|
| `1119eb8` | Phase 0 | [HELIX_52_GPU_BASELINE_AUDIT.md](HELIX_52_GPU_BASELINE_AUDIT.md) — toolchain & RAPL audit |
| `46597aa` | Phases 1–3 | Optional native CUDA backend (`cuda_backend.{h,c}`, `helix_cuda_kernels.cu`, `CMakeLists.txt` `HELIX_ENABLE_CUDA`, `scripts/bench_nvidia_cuda.sh`) — **NOT compiled with `nvcc` / NOT HW-tested** |
| *(this commit)* | Phases 9–12 | Fused Vulkan `RMSNorm+QKV` & `RMSNorm+FFN` chains (`2,192` GPU ops, `39.21 PP`, `7.3 ms` xfer), docs & validation report |

## 2. Backend & Feature Validation Matrix

| Capability | Status | Evidence |
|---|---|---|
| **CPU (`scalar`/`avx2`/`avx512-vnni p16`)** | **Physically GPU/CPU-tested** | `339.68 PP / 42.85 TG`, `453.4 MiB` RSS |
| **Vulkan fused `FFN SwiGLU` chain** | **Physically GPU-tested** | **`8.44 tok/s` TG (`3.56×` vs 4.5)**, `85` submits/tok, `rel_err=1.627e-07` |
| **Vulkan fused `RMSNorm+QKV` & `RMSNorm+FFN` chains** | **Physically GPU-tested** | **`39.21 tok/s` PP (`2.12×` vs 4.5)**, `2,192` GPU ops, **`7.3 ms` xfer**, `cos=0.997628` |
| **Hybrid lazy `exec_planner` + `mem_manager`** | **Physically tested** | `233.72 PP / 43.32 TG`, `486.2 MiB` RSS, `cos=1.000000` |
| **NVIDIA CUDA backend + 6 native `.cu` kernels** | **Implemented, NOT compile/HW-tested** | No `nvcc` / NVIDIA GPU on host; run `scripts/bench_nvidia_cuda.sh` on CUDA host |
| **CUDA Graphs / FP8 / NVFP4 / TMA / NCCL** | **Capability detection / design only** | Requires CUDA host |
| **AMD HIP/ROCm / Intel Level Zero / Apple Metal** | **Probe only / NOT implemented** | No AMD/Level-Zero/Apple hardware |
| **RAPL Power / Energy / Tokens-per-Watt** | **NOT MEASURED** | `/sys/class/powercap/intel-rapl:0/energy_uj` returned `Permission denied` |

## 3. Known Limitations

- Single-host integrated-GPU laptop cannot validate NVIDIA CUDA, AMD ROCm, Apple Metal, multi-GPU NVLink/NCCL, or unprivileged RAPL power draw.
- Adding intra-layer `RMSNorm` barriers reduced CPU work and transfer (`7.3 ms`) while adding minor barrier overhead on single-token GT2 decode (`8.44 -> 6.17 tok/s`) compared to the `FFN`-only chain.
- Full GPU-resident attention + KV cache is the next step to drop submits below `85 / tok`.
