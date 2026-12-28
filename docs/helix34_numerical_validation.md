# Helix 3.4 — Numerical Validation & Parity Report

**Model:** `Qwen3-0.6B-Q4_K_M.gguf` (`SHA-256: 9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`)  
**External Reference:** `llama.cpp` commit `009a11332` (`libllama.so.0.0.8737`, build `8737`)  
**Source Data:** [logit_parity_100_helix32.json](../benchmarks/results/logit_parity_100_helix32.json), [parity_investigation_helix33.json](../benchmarks/results/parity_investigation_helix33.json), [concurrency_longctx_helix33.json](../benchmarks/results/concurrency_longctx_helix33.json)

## 1. 100-Case Direct Logit Parity vs `llama.cpp`

| Metric | Measured Value |
|---|---:|
| Top-1 agreement | **`91 / 100` (`91.0%`)** |
| Cosine similarity (min / median / mean) | `0.989119` / `0.998316` / `0.998020` |
| MAE (median / mean) | `0.1072` / `0.1183` |
| Worst max abs error | `2.4269` (`structured_2`, top-1 matched) |
| Top-5 overlap (mean) | `4.59 / 5` |
| Top-1 mismatch characterization | **9 / 9** are strict top-1/top-2 swaps (`ref_margin = 0.004–0.315`) |

## 2. Root-Cause Isolation (Stage D)

1. **Single-token (`L=1`, `single_5000` / `single_50000`):**
   - `p16 vs --no-repack`: **`max = 0.000000, mae = 0.000000`**
   - `online vs standard`: **`max = 0.000000, mae = 0.000000`**
   - `f16 vs f32` KV: `max = 0.160475–0.221320`
   - `vnni vs avx2-i8`: `max = 0.020726–0.834939`
   - `vnni vs avx2-f32`: `max = 1.839227–1.863266`
2. **Continuous F32 vs Quantized `Q8_K` (`online vs standard`, `f32` KV, `L ≤ 6`):**
   - Under `avx2-f32`: `L=2` `max = 0.000043`, `L=3` `max = 0.000019`, `L=6` `max = 0.000025` (**exact math!**).
   - Under `vnni` (`Q8_K`): `L=2` `max = 0.000003`, `L=3` `max = 0.776842`, `L=6` `max = 0.842826`.
   - **Mechanism:** `Q8_K` activation quantization (`lrintf`) is a discrete step function. A `~1e-6` rounding difference occasionally flips an outlier activation by `±1`, amplifying through 28 layers of `Qwen3-0.6B` into `~0.5–1.5` final logit shift.
3. **Thread & Batch Invariance:**
   - `48 / 48` irregular token counts (`L=1,2,3,4,5,6,7,9,13,31,32,33,35,63,64,65` across `1T/2T/3T/4T`): **`worst_diff = 0.0` (bit-exact vs `1T`)**.
   - `batch=16` vs `batch=64`: **`max_err = 0.000000`** (bit-exact).
4. **Partial-Tile Online Attention (`TILE=64`, `L=31,32,33,63,64,65,129`):**
   - `avx2-f32`, `f32` KV: **`cos = 1.00000000`**, `max_diff = 0.000014–0.000023`, `7/7` top-1 match.
   - `avx2-f32`, `f16` KV: **`cos = 0.99999996–0.99999998`**, `max_diff = 0.0017–0.0027`, `7/7` top-1 match.
5. **Helix 3.4 Changes:** Removing manual `_mm_prefetch` and adding dynamic KV-cache doubling preserve bit-exact arithmetic (`17/17` CTests, `9/9` robustness checks pass).
