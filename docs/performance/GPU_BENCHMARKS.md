# Helix Runtime 4.5 — GPU Benchmarks (Real Hardware)

**Device:** `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, `i915` kernel `7.3.6-100.fc43.x86_64`)  
**Driver:** Mesa `25.3.6` ANV, Vulkan API `1.4.328` (loaded via `dlopen("libvulkan.so.1")`)  
**Memory Heap:** `5.54 GiB` (`5,952,820,224` bytes, **shared host RAM**)  
**Raw JSONs:** `benchmarks/results/helix44_vulkan_intel_uhd.json` (F32 kernels), `benchmarks/results/helix45_qwen3_gpu_vs_cpu.json` (end-to-end `Qwen3-0.6B-Q4_K_M`)

## 1. Real Vulkan SPIR-V Compute vs Scalar F32 CPU Reference (Helix 4.4)

| Operation | Dimensions | Scalar F32 CPU (ms / GFLOP/s) | Vulkan Intel UHD GT2 (ms / GFLOP/s) | Speedup vs Scalar | Max Abs Error |
|---|---|---:|---:|---:|---:|
| `gemm_f32` | `64×64×64` | `0.160 ms` (`3.28`) | `0.382 ms` (`1.37`) | `0.42×` (dispatch-bound) | `4.172e-07` |
| `gemm_f32` | `128×128×128` | `2.725 ms` (`1.54`) | **`0.747 ms` (`5.61`)** | **`3.65×`** | `3.651e-07` |
| `gemm_f32` | `256×256×256` | `36.666 ms` (`0.92`) | **`3.531 ms` (`9.50`)** | **`10.38×`** | `5.513e-07` |
| `gemm_f32` | `512×512×512` | `330.216 ms` (`0.81`) | **`8.766 ms` (`30.62`)** | **`37.67×`** | `4.955e-07` |
| `silu_mul_f32` | `N=8192` | `0.05 ms` | `0.64 ms` (dispatch-bound) | `0.08×` | `7.15e-07` |

## 2. Direct Quantized SPIR-V Parity (Helix 4.5)

| Format | Dimensions | Cosine vs CPU Scalar | Max Abs Error | Sample `yc[0]` vs `yv[0]` | Status |
|---|---|---:|---:|---:|---|
| `Q4_K` (`144 B/blk`) | `128×512 × 2` | `1.0000000` | `1.221e-04` | `53.8414` vs `53.8415` | PASS (hardware) |
| `Q6_K` (`210 B/blk`) | `128×512 × 2` | `1.0000000` | `1.373e-04` | `110.8199` vs `110.8199` | PASS (hardware) |
| `Q8_0` (`34 B/blk`) | `128×512 × 2` | `1.0000000` | `1.907e-06` | `2.7425` vs `2.7425` | PASS (hardware) |

## 3. End-to-End `Qwen3-0.6B-Q4_K_M` (`4T`, `ctx=512`, `f16` KV, Helix 4.5)

| Mode | Load | PP (tok/s) | TG (tok/s) | Top-1 | Cosine vs CPU | RSS (MiB) | GPU / CPU Ops | Disp / Xfer (ms) | Persist GPU Buf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CPU (`avx512-vnni` `p16`)** | **`699.1 ms`** | **`235.84`** | **`34.70`** | `785` | `1.000000` | **`455.0`** | `0 / 0` | `0 / 0` | `0.0 MiB` |
| **Vulkan (`Q4_K`+`Q6_K`)** | `1090.9 ms` | `18.51` | `2.37` | `785` | `0.997637` | `839.6` | `1576 / 0` | `4228.3 / 19.0` | `372.4 MiB` |
| **Hybrid (`work >= 65536`)** | `809.9 ms` | `54.29` | `27.07` | `785` | `0.998523` | `865.9` | `56 / 1520` | `297.1 / 6.8` | `372.4 MiB` |

All three modes produced identical greedy output: `"The capital of France is Paris."`. See [HELIX_45_VALIDATION_REPORT.md](../audit/HELIX_45_VALIDATION_REPORT.md) for the full analysis.

## 4. Milestone B.2 Progression (`Qwen3-0.6B-Q4_K_M`, `Intel UHD GT2`)

| Stage | Submits / tok | Vulkan `disp` | Vulkan PP | Vulkan TG | Hybrid PP |
|---|---:|---:|---:|---:|---:|
| Helix 4.5 (1-thr/row) | `197` | `4228.3 ms` | `18.51 tok/s` | `2.37 tok/s` | `54.29 tok/s` |
| Milestone B (32-thr coalesced) | `197` | `3732.2 ms` | `19.01 tok/s` | `2.69 tok/s` | `38.16 tok/s` |
| **Milestone B.2 (cmd-buf batch + planner)** | **`113`** | **`2335.7 ms`** | **`29.89 tok/s`** | **`4.38 tok/s`** | **`186.26 tok/s`** |

Raw JSON: [helix50_mb2_optimized.json](../../benchmarks/results/helix50_mb2_optimized.json). Full validation: [HELIX_50_MB2_VALIDATION.md](../audit/HELIX_50_MB2_VALIDATION.md).

## Important Honesty Caveats

- Section 1 (`gemm_f32`) includes full per-call buffer alloc + upload + compute + fence wait + download + free and compares against Helix's **scalar F32 reference**, **NOT** against Helix's quantized `Q4_K`/`Q6_K` AVX-512 VNNI `p16` CPU engine.
- On this integrated GPU (`Intel UHD GT2`), the initial 1-thread-per-row byte-unpacking SPIR-V shader is **compute-bound** (`99.6%` dispatch vs `0.4%` transfer), so optimized AVX-512 VNNI `p16` CPU remains **`14.6×` faster on decode** than full Vulkan and **`4.3×` faster on prefill / `1.28×` faster on decode** than hybrid. `--backend auto` therefore selects `cpu`.
- `Qwen3-1.7B` / `4B` full Vulkan offload, `llama.cpp` GPU comparisons, energy per token, and hardware GPU utilization counters were **NOT MEASURED** in this run.
