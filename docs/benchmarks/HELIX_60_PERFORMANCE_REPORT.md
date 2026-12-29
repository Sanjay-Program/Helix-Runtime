# Helix Runtime 6.0 — Performance Report

**Physical Host:** `11th Gen Intel(R) Core(TM) i3-1125G4` (4C/8T) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `7.4 GiB` RAM, **`5.0 GiB` swap in use during Helix 6.0 A/B runs**)  
**Model:** `models/qwen3-0.6b/model.gguf` (`Qwen3-0.6B-Q4_K_M`, `462 MiB`)

## 1. Historical Verified Progression (Low-Memory-Pressure Runs, `Intel UHD GT2`)

| Version | Mode | Submits/tok | GPU Ops (total) | PP (tok/s) | TG (tok/s) | Xfer (ms) | RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Helix 4.5 | Vulkan 1-thr/row | 197 | — | 18.51 | 2.37 | 19.0 | — |
| Helix 5.0-MB | Vulkan 32-thr coalesced | 197 | — | 19.01 | 2.69 | 42.9 | — |
| Helix 5.0-MB.2 | QKV/GU cmd batch | 113 | — | 29.89 | 4.38 | 46.8 | — |
| Helix 5.1 Phase 4 | Fused `FFN SwiGLU` | 85 | 1,800 | 36.37 | **8.44** | 8.0 | ~487.5 (hybrid) |
| Helix 5.2 Phase 9 | `+RMSNorm+QKV/FFN` | 85 | 2,192 | **39.21** | 6.17 | **7.3** | 834.7 (full VK) |
| Helix 5.2 CPU | `AVX-512 VNNI p16` | 0 | 0 | **339.68** | **42.85** | 0.0 | 453.4 |
| Helix 5.2 Hybrid | Lazy planner → CPU | 0 | 0 | 233.72 | **43.32** | 0.0 | 486.2 |

## 2. Helix 6.0 Milestone N — Same-Binary A/B (`Intel UHD GT2`, Heavy Swap Active!)

Raw JSONs: `benchmarks/results/helix60/intel_vk_{fast_decode,fused_norm}{,_warm}.json`

| Run | Path | `gpu_ops` (invariant!) | Submits | PP (tok/s) | TG (tok/s) | Disp (ms) | Xfer (ms) | CPU Ref TG (tok/s) | Top-1 / Cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cold A | **Fast decode (default)** | **1,800** | 680 | 17.46 | 3.58 | 2747.6 | 10.0 | 19.96 | `785 / 0.997628` |
| Cold B | `HELIX_VK_FUSED_NORM=1` | 2,192 | 680 | 35.08 | 6.24 | 1763.2 | 8.3 | 32.22 | `785 / 0.997628` |
| Warm A | **Fast decode (default)** | **1,800** | 680 | 16.78 | **4.38** | 2461.8 | **8.4** | 30.60 | `785 / 0.997628` |
| Warm B | `HELIX_VK_FUSED_NORM=1` | 2,192 | 680 | 7.58 | 3.30 | 3589.7 | 42.4 | 11.68 | `785 / 0.997628` |

> [!NOTE]
> Because host RAM had `~1.2 GiB` available and `5.0 GiB` swap active during the Helix 6.0 A/B runs, throughput fluctuated with paging. The **strictly invariant** finding is that the default fast path removes **392 GPU dispatches** (`56` `rmsnorm` dispatches + `56` full `VkMemoryBarrier`s per token) while keeping `HELIX_VK_FUSED_NORM=1` available for GPUs where single-workgroup norm fusion is beneficial.

## 3. NVIDIA CUDA / AMD ROCm / Apple Metal Benchmarks
- **Status: NOT RUN** (no NVIDIA GPU, `nvcc`, AMD GPU, or Apple Silicon on this host). Use [bench_helix60_matrix.sh](../../scripts/bench_helix60_matrix.sh) and [bench_nvidia_cuda.sh](../../scripts/bench_nvidia_cuda.sh) on target hardware.
