# Helix Runtime 4.1 — Benchmark Validation Report

**Date:** 2026-12-29  
**Raw JSON:** `benchmarks/results/helix41_validation.json`  
**Host:** `11th Gen Intel(R) Core(TM) i3-1125G4 @ 2.00GHz` (4C/8T, `7.4 GiB` RAM, Fedora Linux 43, GCC `15.3.1`)  
**CPU Regime During Run:** governor `powersave`, `cpu0_freq_khz` = `1240488` (before) / `1300000` (after), temps `41–50 °C`  
**External Reference:** `llama-bench` commit `009a11332` (build `8737`), CPU backend, `-ngl 0 -ctk f16 -ctv f16`

## 1. Model Checksums (Matched Identical Files)

| Model | File | SHA-256 |
|---|---|---|
| Qwen3-0.6B (`Q4_K_M`) | `models/qwen3-0.6b/model.gguf` | `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14` |
| Qwen3-1.7B (`Q4_K_M`) | `models/qwen3-1.7b/model.gguf` | `72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb` |
| Qwen3-4B (`Q4_K_M`, tied) | `models/qwen3-4b/model.gguf` | `fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3` |

## 2. Same-Session Single-Request Results (Helix VNNI vs `llama-bench`)

| Model | Workload (4T, `f16` KV) | Helix PP (tok/s, med ± std) | `llama-bench` PP (avg ± std) | PP Ratio | Helix TG (tok/s, med ± std) | `llama-bench` TG (avg ± std) | TG Ratio | Helix Peak RSS (MiB) |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-0.6B** | `pp128 tg64`, `b=64`, `r=3` | **203.89** ± 40.14 | 120.29 ± 3.60 | **1.69×** | 33.80 ± 0.54 | **35.11** ± 0.74 | 0.96× | 443.50 |
| **Qwen3-1.7B** | `pp128 tg32`, `b=64`, `r=2` | **79.22** ± 1.81 | 52.56 ± 0.32 | **1.51×** | **14.22** ± 0.27 | 13.06 ± 3.19 | **1.09×** | 1147.75 |
| **Qwen3-4B** | `pp28 tg32`, `b=32`, `r=2` | **18.82** ± 5.47 | 13.01 ± 1.96 | **1.45×** | **6.06** ± 1.26 | 6.01 ± 0.25 | **1.01×** | 2813.45 |

## 3. Concurrent Server Results (Separate from Single-Request)

Measured via `python3 tests/test_server.py` (`Qwen3-0.6B-Q4_K_M`, 4 simultaneous HTTP clients, distinct prompts, `gen_mu` turn serialization):

- All 4/4 requests returned exact isolated answers with zero token contamination.
- **Latency:** P50 = `1120 ms`, P95 = `1653 ms`, P99 = `1653 ms`.
- **Short 30s soak (`benchmarks/results/helix41_soak_30s.json`):** `ok=93`, `expected_404=93`, `unexpected_errors=0`, `rps=3.1`, P50 = `319.2 ms`, P95 = `345.9 ms`, P99 = `351.2 ms`, RSS rock-flat at `419.6 MiB` across all 9 samples, `kv_used_blocks=0`.

## 4. Regime Comparison & Caveats

- Because the host CPU remained in `powersave` around `1.24–1.30 GHz` during this session, absolute throughput is lower than the historical Helix 3.4 runs (`benchmarks/results/helix34_results.json`, `qwen3_1_7b_helix34.json`, `qwen3_4b_helix34.json`, recorded at higher turbo clocks). Both Helix and `llama-bench` slowed together in this session.
- **Honest verdict:** On this matched Intel i3-1125G4 run, Helix shows a clear **prefill advantage (`1.45×–1.69×`)** across `0.6B`, `1.7B`, and `4B`, and **near-parity decode (`0.96×–1.09×`)** — **not** a universal speed advantage across all workloads or hardware.
- **Not benchmarked:** AMD Zen CPUs, ARM64 NEON/SVE CPUs, long-run 24-hour throughput stability, and multi-sequence batched decode.
