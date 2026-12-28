# Helix 3.4 — Multi-Model Compatibility & Feasibility Matrix

> **Policy:** No models were downloaded without explicit user authorization. Only models verified by real inference on disk are marked **Verified**.

## 1. Architecture Support Status

| Architecture | GGUF Metadata | Q/K RMSNorm | QKV Bias | Status |
|---|---|---|---|---|
| `qwen3` | Supported (`qwen3.*`) | Required | None | **Verified** on `Qwen3-0.6B-Q4_K_M` |
| `qwen2` (`Qwen2.5`) | Parsed (`qwen2.*`) | Disabled (`has_qk_norm=0`) | Rejected explicitly until wired | **Structural only** (unverified on weights) |
| Other architectures | — | — | — | **Unsupported** (clear error returned) |

## 2. Quantization Formats

| Format | Block Size | Bytes / Block | Scalar Ref | AVX2 | AVX-512 VNNI | `p16` Repack |
|---|---:|---:|---|---|---|---|
| `F32` | 1 | 4 | Yes | Yes | Fallback | No |
| `F16` | 1 | 2 | Yes | Yes (`F16C`) | Fallback | No |
| `BF16` | 1 | 2 | Yes | Fallback | Fallback | No |
| `Q4_0` | 32 | 18 | Yes | Fallback | Fallback | No |
| `Q4_1` | 32 | 20 | Yes | Fallback | Fallback | No |
| `Q8_0` | 32 | 34 | Yes | Yes | Fallback | No |
| `Q4_K` | 256 | 144 | Yes | Yes | Yes | **Yes** (`+5.56%`) |
| `Q5_K` | 256 | 176 | Yes | Yes | Yes | No |
| `Q6_K` | 256 | 210 | Yes | Yes | Yes | **Yes** (`+0.95%`) |
| `Q8_K` (act) | 256 | 292 | Yes | Yes (bit-exact) | Used by VNNI | — |

## 3. Verified Multi-Model Results on This Host (`7.4 GiB` RAM, `5.8 GiB` Disk Free After Downloads)

| Model (`Q4_K_M`) | On Disk? | File Size | Tied? | Parity vs `llama.cpp` (`TOK28`) | `4T` Prefill (`Helix` vs `llama`) | `4T` Decode (`Helix` vs `llama`) | Peak RSS | Status |
|---|---|---:|---|---|---|---|---:|---|
| **Qwen3-0.6B** | **Yes** | `461.8 MiB` | No | `91/100` top-1 (`cos=0.9980`) | `pp128`: **`370.34`** vs `180.98` (**`2.05×`**) | `tg64`: **`47.06`** vs `38.70` (**`1.22×`**) | `436.8 MiB` | **Verified** |
| **Qwen3-1.7B** | **Yes** | `1223.0 MiB` | No | **`785/785`** (`cos=0.9938`, `top5=4/5`) | `pp128`: **`145.96`** vs `81.60` (**`1.79×`**) | `tg32`: **`18.26`** vs `16.77` (**`1.09×`**) | `1133.5 MiB` | **Verified** |
| **Qwen3-4B** | **Yes** | `2381.6 MiB` | **Yes** | **`785/785`** (`cos=0.9949`, **`top5=5/5`**) | `pp28`: **`43.24`** vs `28.39` (**`1.52×`**) | `tg32`: **`8.34`** vs `7.54` (**`1.11×`**) | `2825.8 MiB` | **Verified** |
| **Qwen3-8B** | No | `~5.00 GiB` | No | — | — | — | — | **Skipped (unsafe: `5.8 GiB` disk free, `3.5 GiB` RAM avail)** |

*Raw JSONs:* [helix34_results.json](../benchmarks/results/helix34_results.json), [qwen3_1_7b_helix34.json](../benchmarks/results/qwen3_1_7b_helix34.json), [qwen3_4b_helix34.json](../benchmarks/results/qwen3_4b_helix34.json)  
*Use `/tmp/bdna-baseline/helix --model-info <path.gguf>` on any candidate GGUF before loading to verify tensor types, unsupported count, tied embeddings, and host `MemAvailable` feasibility.*
