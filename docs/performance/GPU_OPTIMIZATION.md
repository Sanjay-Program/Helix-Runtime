# Helix Runtime 5.0 — GPU Optimization Results (Milestone B)

**Hardware Tested:** `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, `i915`, Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared system RAM heap, Fedora Linux 43, `11th Gen Intel Core i3-1125G4`, `7.4 GiB` RAM)  
**Raw JSONs:**  
- Before (Helix 4.5, 1-thread/row): `benchmarks/results/helix45_qwen3_gpu_vs_cpu.json`  
- After (Helix 5.0-MB, 32-thread coalesced `Q4_K` + `Q6_K`): `benchmarks/results/helix50_mB_vulkan_opt.json`

## 1. Isolated Quantized Kernel Microbenchmarks (`Intel UHD GT2`)

| Kernel & Shape | Before (1-thread/row) | After (32-thread coalesced) | Speedup | Effective Bandwidth |
|---|---:|---:|---:|---:|
| **`Q4_K lm_head` (`151936 × 1024 × 1`)** | — *(unmeasured isolated)* | **`5.921 ms` (`52.55 GOPS`)** | — | **`14.78 GB/s`** |
| **`Q6_K ffn_dn` (`1024 × 3072 × 1`)** | `1.560 ms` (`4.03 GOPS`) | **`0.405 ms` (`15.54 GOPS`)** | **`3.85×`** | **`6.38 GB/s`** |
| **`Q6_K lm_head` (`151936 × 1024 × 1`)** | `47.474 ms` (`6.55 GOPS`) | **`11.580 ms` (`26.87 GOPS`)** | **`4.10×`** | **`11.02 GB/s`** |
| **`Q4_K q_proj` (`2048 × 1024 × 1`)** | — | `0.393–1.060 ms` *(fence-latency bound)* | — | `1.11–3.00 GB/s` |

## 2. Numerical Parity (`Intel UHD GT2` vs CPU Scalar)

| Format | Dimensions | Cosine | Before `max_err` (4.5) | After `max_err` (5.0-MB) | Improvement |
|---|---|---:|---:|---:|---:|
| **`Q4_K`** | `128×512 × 2` | **`1.0000000`** | `1.221e-04` | **`3.624e-05`** | **`3.37×` tighter** |
| **`Q6_K`** | `128×512 × 2` | **`1.0000000`** | `1.373e-04` | **`7.629e-05`** | **`1.80×` tighter** |
| **`Q8_0`** | `128×512 × 2` | **`1.0000000`** | `1.907e-06` | **`1.907e-06`** | Identical |

## 3. End-to-End `Qwen3-0.6B-Q4_K_M` (`4T`, `ctx=512`, `f16` KV)

| Mode | Helix 4.5 (1-thr/row) | Helix 5.0-MB (32-thr coalesced) | Note |
|---|---|---|---|
| **Vulkan `disp` total** | `4228.3 ms` | **`3732.2 ms` (`-11.7%`)** | `1,576` GPU ops, `0` CPU fallbacks |
| **Vulkan decode (`tg`)** | `2.37 tok/s` | **`2.69 tok/s` (`+13.5%`)** | Exact text: `"The capital of France is Paris."` |
| **Vulkan prefill (`pp`)** | `18.51 tok/s` | **`19.01 tok/s` (`+2.7%`)** | Host CPU under heavier load (`147` vs `236 tok/s`) |
| **CPU (`avx512-vnni` `p16`)** | `235.84 PP / 34.70 TG` | `147.23 PP / 35.96 TG` | Still primary fastest backend on i3-1125G4 |
| **Hybrid (`work >= 65536`)** | `54.29 PP / 27.07 TG` | `38.16 PP / 32.86 TG` | `56` GPU ops / `1,520` CPU ops |

*(Variance note: background system load differed between the 4.5 and 5.0-MB runs — CPU `pp` fell from `235.84` to `147.23 tok/s`, yet full Vulkan still beat its previous `pp`, `tg`, and `disp`!)*

## 4. Milestone B.2 Command-Buffer Batching & Cost-Planner Results (`Intel UHD GT2`)

See [HELIX_50_MB2_VALIDATION.md](../audit/HELIX_50_MB2_VALIDATION.md) and [helix50_mb2_optimized.json](../../benchmarks/results/helix50_mb2_optimized.json):
- **`vkQueueSubmit` / `vkWaitForFences`:** `1,576 -> 904` total (**`197 -> 113 / token`, `-42.6%`**).
- **Vulkan `disp` total:** `3732.2 ms -> 2335.7 ms` (**`-37.4%` vs MB, `-44.8%` vs Helix 4.5**).
- **Vulkan prefill (`pp`):** `19.01 -> 29.89 tok/s` (**`+57.2%` vs MB, `+61.5%` vs Helix 4.5**).
- **Vulkan decode (`tg`):** `2.69 -> 4.38 tok/s` (**`+62.8%` vs MB, `+84.8%` vs Helix 4.5**).
- **Hybrid (`exec_planner`):** `38.16 -> 186.26 tok/s` (**`4.88×` faster**, honest `gpu=0, cpu=1576`, `cos=1.000000`).
- **Next targets (Milestone C+):** GPU RMSNorm/RoPE/attention/SiLU to collapse submits `113 -> ~29/tok`, whole-mmap `VK_EXT_external_memory_host` zero-copy import, and lazy GPU weight upload in hybrid mode.
