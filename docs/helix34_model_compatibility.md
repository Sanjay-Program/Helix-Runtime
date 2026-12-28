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

## 3. Target Qwen3 Model Sizing on This Host (`7.4 GiB` RAM, `2.2–2.6 GiB` Available, `9.3 GiB` Disk Free)

| Model (`Q4_K_M`) | On Disk? | Est. File Size | `f16` KV (`ctx=512` / `2048` / `4096`) | Tied Embeddings? | Recommended Mode on This Laptop | Status |
|---|---|---:|---|---|---|
| **Qwen3-0.6B** | **Yes** (`461.8 MiB`) | `461.8 MiB` | `28→56` / `28→224` / `28→448 MiB` | No | Default `p16` VNNI, `ctx=2048` | **Verified** (`17/17` CTest, `9/9` robust, `48/48` conc) |
| **Qwen3-1.7B** | No (auth required) | `~1.05–1.28 GiB` | `~28→56` / `224` / `448 MiB` | Typical (supported by Helix 3.4 guard!) | `--no-repack` or `ctx=1024`, close browser apps first | **Not tested** (needs authorization + download) |
| **Qwen3-4B** | No (auth required) | `~2.50 GiB` | `~36→72` / `288` / `576 MiB` | Typical | Requires freeing host RAM (`>3.5 GiB` avail) + `--no-repack` | **Not tested** (exceeds current `2.2 GiB` avail) |
| **Qwen3-8B** | No (auth required) | `~5.00 GiB` | `~36→72` / `288` / `576 MiB` | No | **Unsafe** on 7.4 GiB host (heavy swap/OOM risk) | **Not recommended** on 8 GB RAM |

*Use `/tmp/bdna-baseline/helix --model-info <path.gguf>` on any candidate GGUF before loading to verify tensor types, unsupported count, tied embeddings, and host `MemAvailable` feasibility.*
