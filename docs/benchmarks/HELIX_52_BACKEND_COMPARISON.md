# Helix Runtime 5.2 — Cross-Backend Comparison (Verified Hardware Only)

**Tested Host:** `11th Gen Intel(R) Core(TM) i3-1125G4` (4C/8T, `7.4 GiB` RAM) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host heap, `0 MiB` dedicated VRAM)  
**Model:** `models/qwen3-0.6b/model.gguf` (`Q4_K_M`, `ctx=512`, `f16` KV, `4` CPU threads, identical prompt `"What is the capital of France?"`)  
**Raw JSONs:** `helix45_qwen3_gpu_vs_cpu.json`, `helix50_mB_vulkan_opt.json`, `helix50_mb2_optimized.json`, `helix51_vk_ffn_chain.json`, `helix52_vk_norm_fused.json`

## 1. Real Measured `Qwen3-0.6B-Q4_K_M` Progression

| Backend / Stage | Submits / tok | Total GPU Ops | `disp` (ms) | `xfer` (ms) | PP (tok/s) | TG (tok/s) | RSS (MiB) | Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CPU (`avx512-vnni p16`, 5.2 run)** | `0` | `0` | `0.0` | `0.0` | **`339.68`** | **`42.85`** | **`453.4`** | `1.000000` |
| **Hybrid (lazy `exec_planner`, 5.2 run)** | `0` | `0` | `0.0` | `0.0` | `233.72` | **`43.32`** | `486.2` | `1.000000` |
| Vulkan 4.5 (1-thr/row) | `197` | `1,576` | `4228.3` | `19.0` | `18.51` | `2.37` | `839.6` | `0.997637` |
| Vulkan 5.0-MB (32-thr coalesced) | `197` | `1,576` | `3732.2` | `42.9` | `19.01` | `2.69` | `840.9` | `0.997631` |
| Vulkan 5.0-MB.2 (`QKV`/`GU` batch) | `113` | `1,576` | `2335.7` | `46.8` | `29.89` | `4.38` | `824.9` | `0.997631` |
| **Vulkan 5.1 (Fused FFN chain)** | **`85`** | `1,800` | **`1459.8`** | `8.0` | `36.37` | **`8.44`** | `840.5` | `0.997628` |
| **Vulkan 5.2 (+Fused `RMSNorm` chains)** | **`85`** | **`2,192`** | `1672.3` | **`7.3`** | **`39.21`** | `6.17` | `834.7` | `0.997628` |

## 2. Power / Energy & Cost Status

- **Intel RAPL (`energy_uj`):** `Permission denied` for non-root user on this host — **Joules/token and tokens/Watt are NOT MEASURED** (never substitute TDP estimates).
- **NVIDIA CUDA / AMD ROCm / Apple Metal:** **NOT MEASURED** (no physical GPU on host).

## 3. Honest Takeaway

- On `i3-1125G4 + UHD GT2`, **fused FFN chain** (`8.44 tok/s`, `3.56×` vs Helix 4.5) was the fastest full-GPU decode path, while **fused `RMSNorm+QKV/FFN` chains** delivered peak full-GPU prefill (**`39.21 tok/s`**, `2.12×` vs 4.5) and lowest transfer (**`7.3 ms`**), with the extra intra-layer barriers trading ~`2.27 tok/s` on single-token decode.
- **CPU `avx512-vnni p16`** remains the fastest backend on this integrated-GPU laptop, so `--backend auto` and `BDNA_GPU_HYBRID` honestly select CPU.
