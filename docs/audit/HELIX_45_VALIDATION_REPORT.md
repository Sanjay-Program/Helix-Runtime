# Helix Runtime 4.5 — Real GPU-Accelerated Quantized LLM Validation Report

**Date:** 2026-12-29  
**Version:** `4.5.0-alpha.1` (`HELIX_ABI_VERSION=1`)  
**Base Commit:** `main` @ `827fcab` *(uncommitted working tree; no commit, push, merge, tag, release, or license change performed)*  
**Hardware Tested:** `11th Gen Intel(R) Core(TM) i3-1125G4` + `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, `i915`, Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host heap, Fedora Linux 43, `7.4 GiB` RAM)  
**Raw Benchmark JSON:** `benchmarks/results/helix45_qwen3_gpu_vs_cpu.json`

## 1. Direct Answers to All 8 Acceptance Questions

1. **Does Qwen3 actually execute transformer operations on the GPU?**  
   **YES.** `models/qwen3-0.6b/model.gguf` executed **`1,576` real quantized Vulkan compute dispatches (`0` CPU fallbacks)** across all 28 transformer layers and the LM head on **`Intel(R) UHD Graphics (TGL GT2)`**, producing exact output **`"The capital of France is Paris."`** (`top1 = 785 == 785`, `cos = 0.997637`).
2. **Which layers and quantization formats execute on GPU?**  
   - Layers: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` across all 28 layers + `output.weight` LM head (`372.4 MiB` persistent unified GPU buffers).
   - Quantization formats validated directly on Intel UHD GT2 (`cos = 1.0000000`): **`Q4_K`**, **`Q6_K`**, **`Q8_0`** (raw GGUF blocks decoded directly in SPIR-V 1.3 via `GLSL.std.450 UnpackHalf2x16`).
3. **Which layers remain on CPU?**  
   Token embedding lookup, RMSNorm, Q/K RMSNorm, RoPE, causal GQA attention, KV-cache storage, SiLU·mul inside `qwen3.c` (standalone Vulkan `silu_mul_f32` exists in `src/backend/vulkan/`), and sampling.
4. **Is hybrid inference faster than optimized CPU inference?**  
   **NO on this integrated GPU (`i3-1125G4` + `UHD GT2`).** Pure CPU (`avx512-vnni` `p16`) is **`4.3×` faster on prefill** (`235.84` vs `54.29 tok/s`) and **`1.28×` faster on decode** (`34.70` vs `27.07 tok/s`) than hybrid, and **`14.6×` faster on decode** than full Vulkan (`2.37 tok/s`) because the initial scalar byte-unpacking SPIR-V shader is compute-bound (`99.6%` dispatch time, only `0.4%` transfer!). `--backend auto` therefore honestly selects `cpu`.
5. **Does GPU execution reduce CPU utilization?**  
   During full Vulkan mode, matrix multiplication executes on the GT2 EUs rather than CPU cores, while `4228.3 ms` dispatch vs `19.0 ms` memcpy keeps CPU light during fence waits (exact `perf` / `intel_gpu_top` counters not available locally).
6. **Does it reduce total energy consumption?**  
   **NOT MEASURED** (no RAPL / hardware power meter read in this run).
7. **What happens under concurrent requests?**  
   Helix 4.3 continuous batching (`22/22` → `24/24` CTests) and `tests/test_server.py` (`9/9`, `4`-client `P50 = 1009 ms`, `P95 = 1100 ms`, `rss = 423.1 MiB`) remain fully green.
8. **What hardware has actually been tested?**  
   `Intel Core i3-1125G4` + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`). NVIDIA CUDA, AMD ROCm, Intel Level Zero, and ARM64 are **NOT TESTED**.

## 2. Phase 2 — Direct Quantized SPIR-V Shader Parity (`Intel UHD GT2`)

| Format | Dimensions | Cosine vs CPU Scalar | Max Abs Error | Sample `yc[0]` vs `yv[0]` | Status |
|---|---|---:|---:|---:|---|
| **`Q4_K`** (`144 B/blk`) | `128×512 × 2` | **`1.0000000`** | `1.221e-04` | `53.8414` vs `53.8415` | **PASS (hardware)** |
| **`Q6_K`** (`210 B/blk`) | `128×512 × 2` | **`1.0000000`** | `1.373e-04` | `110.8199` vs `110.8199` | **PASS (hardware)** |
| **`Q8_0`** (`34 B/blk`) | `128×512 × 2` | **`1.0000000`** | `1.907e-06` | `2.7425` vs `2.7425` | **PASS (hardware)** |

*(Bug caught & fixed during validation: `GLSL_UnpackHalf2x16` opcode was `58` (`PackHalf2x16`) instead of `62` (`UnpackHalf2x16`), plus missing `c.c0` `OpPhi` initializer in `gen_spirv.py`.)*

## 3. End-to-End `Qwen3-0.6B-Q4_K_M` Comparison (Identical Model & Prompt)

| Mode | Device | Load | PP (tok/s) | TG (tok/s) | Top-1 | Cosine vs CPU | RSS (MiB) | GPU Ops / CPU Ops | Disp / Xfer (ms) | Persist GPU Buf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CPU (`avx512-vnni` `p16`)** | `i3-1125G4` (4T) | **`699 ms`** | **`235.84`** | **`34.70`** | `785` | `1.000000` | **`455.0`** | `0 / 0` | `0 / 0` | `0.0 MiB` |
| **Vulkan (`Q4_K`+`Q6_K`)** | `Intel UHD GT2` | `1091 ms` | `18.51` | `2.37` | `785` | **`0.997637`** | `839.6` | **`1576 / 0`** | `4228.3 / 19.0` | **`372.4 MiB`** |
| **Hybrid (`work >= 65536`)** | CPU + `UHD GT2` | `810 ms` | `54.29` | `27.07` | `785` | **`0.998523`** | `865.9` | **`56 / 1520`** | `297.1 / 6.8` | `372.4 MiB` |

All three modes produced identical greedy output: **`"The capital of France is Paris."`**

## 4. Test Matrix

| Suite | Status |
|---|---|
| CMake Release build (`-j2`) | **PASS** (zero warnings) |
| CTest (`24/24`, `2.82 s`) | **PASS** (includes `continuous_batch`, `backends`, `vulkan_qwen3`) |
| `tests/test_server.py` | **PASS (`9/9`, `P95=1100 ms`)** |
| `tests/test_helix31_robust.py` | **PASS (`9/9`)** |
| `scripts/audit_release.py` | **PASS (`pass=7 warn=1 fail=0`)** |
| `Qwen3-1.7B` / `4B` full Vulkan offload | **NOT TESTED** (`1.2–2.4 GiB` mmap + persistent GPU buffer tight on 8 GB RAM) |
| ASan / UBSan / TSan / `valgrind` | **NOT TESTED** (not installed locally) |
| CUDA / ROCm / Level Zero | **NOT TESTED** (no hardware/SDK) |

## 5. Next Steps for Fast Vulkan GPU (Helix 4.6)

- Replace byte-at-a-time 1-thread-per-row `Q4_K`/`Q6_K` shaders with **subgroup-cooperative `uint32` vectorized dot-products** + `VK_KHR_shader_float16_int8` / shared-memory tiled GEMM.
- Move `output.weight` and layer buffers directly into `DEVICE_LOCAL` / zero-copy imported mmap (`VK_EXT_external_memory_host`) to eliminate duplicate `~372 MiB` host RAM usage on unified-memory iGPUs!
- Benchmark on a discrete GPU where Vulkan bandwidth far exceeds CPU DRAM bandwidth.
