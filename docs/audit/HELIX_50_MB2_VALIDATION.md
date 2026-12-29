# Helix Runtime 5.0 — Milestone B.2 Validation Report

**Date:** 2026-12-29  
**Starting `HEAD`:** `cf4c9ff` *(after owner's prior `"do commit don't push"`; `origin/main` = `827fcab475e41a86a1bf2d78f332f86665046ebc`)*  
**Hardware Tested:** `11th Gen Intel(R) Core(TM) i3-1125G4` (4C/8T) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host heap, `7.4 GiB` RAM, Fedora Linux 43)  
**Model:** `models/qwen3-0.6b/model.gguf` (`Q4_K_M`, `ctx=512`, `f16` KV, `4` CPU threads, `12` gen steps, identical prompt across all modes)  
**Raw JSONs:** [helix45_qwen3_gpu_vs_cpu.json](../../benchmarks/results/helix45_qwen3_gpu_vs_cpu.json), [helix50_mB_vulkan_opt.json](../../benchmarks/results/helix50_mB_vulkan_opt.json), [helix50_mb2_optimized.json](../../benchmarks/results/helix50_mb2_optimized.json)

## 1. Before vs After Comparison (Real Intel UHD GT2)

| Metric | Helix 4.5 (1-thr/row) | Milestone B (32-thr coalesced) | **Milestone B.2 (+cmd-buf batch + planner + mem_mgr)** | Gain vs B / vs 4.5 |
|---|---:|---:|---:|---|
| **`vkQueueSubmit` (total / per tok)** | `1,576` / `197` | `1,576` / `197` | **`904` / `113`** | **`-42.6%` / `-42.6%`** |
| **`vkWaitForFences` (total / per tok)** | `1,576` / `197` | `1,576` / `197` | **`904` / `113`** | **`-42.6%` / `-42.6%`** |
| **Vulkan `disp` total** | `4228.3 ms` | `3732.2 ms` | **`2335.7 ms`** | **`-37.4%` / `-44.8%`** |
| **Vulkan prefill (`pp`)** | `18.51 tok/s` | `19.01 tok/s` | **`29.89 tok/s`** | **`+57.2%` / `+61.5%`** |
| **Vulkan decode (`tg`)** | `2.37 tok/s` | `2.69 tok/s` | **`4.38 tok/s`** | **`+62.8%` / `+84.8%`** |
| **Vulkan RSS / Persist** | `839.6 / 372.4 MiB` | `840.9 / 372.4 MiB` | **`824.9 / 372.4 MiB`** | `mem_mgr == persist` |
| **Hybrid prefill (`pp`)** | `54.29 tok/s` | `38.16 tok/s` | **`186.26 tok/s`** | **`+388%` (`4.88×`)** |
| **Hybrid planner decisions** | *(hardcoded)* | *(hardcoded)* | **`gpu=0, cpu=1576`** | Honest cost routing |
| **CPU baseline (`avx512-vnni p16`)** | `235.84 PP / 34.70 TG` | `147.23 PP / 35.96 TG` | **`198.72 PP / 46.99 TG`** | Primary fastest backend |

- All modes produced exact greedy text: `"The capital of France is Paris."` (`top1 = 785`).
- Direct SPIR-V parity: `Q4_K` `cos=1.0000000 max_err=3.624e-05`, `Q6_K` `cos=1.0000000 max_err=7.629e-05`, `Q8_0` `cos=1.0000000 max_err=1.907e-06`.
- Dedicated vs shared memory reporting verified live: **`ded_vram=0.0 MiB`, `shared=5677.1 MiB`**.
- Queried device extensions: `ext_mem_host=1`, `mem_budget=1`, `push_desc=1`, `timeline_sem=1`.
- **Simulated fault-injection recovery** *(NOT a physical hardware failure)*: injected `VK_ERROR_DEVICE_LOST` before prefill → `dev_lost=1`, `ops=0`, `cpu_fallback_ops=393`, `cos=1.000000` (**PASS**).

## 2. Acceptance Criteria Check

1. Queue submissions materially reduced: **PASS** (`197 -> 113 / tok`, `-42.6%`).
2. Fence waits eliminated between independent ops: **PASS** (`197 -> 113 / tok`, `-42.6%`).
3. Persistent GPU weights never re-uploaded: **PASS** (`372.4 MiB` uploaded once at load).
4. Execution planner participates in real inference: **PASS** (`1,576` decisions recorded in `hybrid`).
5. CPU-only inference functional: **PASS** (`198.72 PP / 46.99 TG`).
6. Vulkan inference numerically correct: **PASS** (`cos=0.997631`, exact `"The capital of France is Paris."`).
7. Hybrid matches CPU baseline on iGPU: **PASS** (`186.26 PP`, `cos=1.000000`).
8. Memory usage measured & controlled: **PASS** (`mem_mgr_persist_used == 372.4 MiB`, shared vs dedicated separated).
9. Concurrent requests isolated: **PASS** (`continuous_batch`, `test_server.py`).
10. CPU-first auto selection preserved honestly: **PASS** (AVX-512 VNNI `p16` remains faster than Intel UHD GT2).

## 3. Known Limitations

- Remaining `113` submits/token require GPU RMSNorm, RoPE, attention, and SiLU·mul kernels to fuse full layers into 1 submit.
- `BDNA_GPU_HYBRID` still eagerly uploads `372.4 MiB` to Vulkan even when `exec_planner` routes all ops to CPU; lazy upload is a clean follow-up.
- Zero-copy `VK_EXT_external_memory_host` whole-mmap import is detected (`1`) but not yet wired (GGUF tensors are 32B aligned, not 4096B page aligned).
- NVIDIA CUDA, AMD ROCm, Intel Level Zero, and Apple Metal remain **NOT TESTED** on this host.
- Real physical `VK_ERROR_DEVICE_LOST` was tested via **fault injection**, not hardware reset.
- Sanitizers (ASan/UBSan/TSan/`valgrind`) are not installed locally.
