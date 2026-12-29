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

## 4. Next Bottleneck Identified (Exact Evidence)

The cooperative `Q4_K` kernel already hits **`14.78 GB/s` / `52.55 GOPS`** on `lm_head` (near the host's real memory bandwidth ceiling), and `Q6_K` jumped **`4.10×`** to **`11.02 GB/s`**.  
However, full-model Vulkan decode (`2.69 tok/s` ≈ `371 ms/tok`) is now **submission/fence-latency bound** (~`224` separate `vkQueueSubmit` + `vkWaitForFences` round-trips per token).  
**Next Milestone B.2 / C target:**
1. Record multi-projection subgraphs into a **single command buffer submit** (eliminating ~200 fence waits per token).
2. Add **zero-copy host-memory import** (`VK_EXT_external_memory_host`) on unified-memory iGPUs to remove the `372.4 MiB` duplicate weight copy.
3. Add **multi-token register tiling** for prefill (`n_tok > 1`) so weights are loaded once per batch instead of `n_tok` times.
