# Helix 3.3 — Numerical Parity Investigation Report

**Model:** `models/qwen3-0.6b/model.gguf` (`Qwen3-0.6B-Q4_K_M`, SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`)  
**External reference:** `llama.cpp` commit `009a11332` (`libllama.so.0.0.8737`, build `8737`, `cp.n_batch = 512`)  
**Raw data:** [logit_parity_100_helix32.json](../../benchmarks/results/logit_parity_100_helix32.json), [parity_investigation_helix33.json](../../benchmarks/results/parity_investigation_helix33.json)

## 1. Summary of 100-Case Parity

Across 100 diverse token sequences (structured prompts, prefixes, single tokens, random short/medium sequences, repeated n-grams, and long sequences up to `L=160`):

| Metric | Value |
|---|---:|
| Top-1 agreement | **91 / 100 (91.0%)** |
| Cosine similarity (min / median / mean) | `0.989119` / `0.998316` / `0.998020` |
| MAE (median / mean) | `0.1072` / `0.1183` |
| Worst max abs error | `2.4269` (`structured_2`, top-1 matched) |
| Top-5 overlap (mean) | `4.59 / 5` |

## 2. All 9 Top-1 Mismatches

Every single mismatch (**9/9**) is a **strict top-1 / top-2 swap** (`ref_top1 == hx_top2` and `hx_top1 == ref_top2`) where the reference `llama.cpp` top-1 margin is between **`0.004` and `0.315`**:

| Case | Len | Cosine | MAE | `llama.cpp` top-1/top-2 (margin) | Helix top-1/top-2 (margin) | Swap? | Worst abs err @ vocab |
|---|---:|---:|---:|---|---|---:|---|
| `single_5000` | 1 | `0.999999` | `0.0032` | `27587/18155 (0.004)` | `18155/27587 (0.004)` | Yes | `0.021 @ 98613` |
| `single_50000` | 1 | `0.998359` | `0.1745` | `27587/397 (0.197)` | `397/27587 (0.082)` | Yes | `0.847 @ 51652` |
| `short_rnd_1` | 2 | `0.997190` | `0.1283` | `198/14 (0.153)` | `14/198 (0.501)` | Yes | `0.715 @ 82818` |
| `short_rnd_7` | 3 | `0.998953` | `0.1920` | `1511/1825 (0.198)` | `1825/1511 (0.223)` | Yes | `1.250 @ 3340` |
| `short_rnd_8` | 4 | `0.996523` | `0.1443` | `284/198 (0.228)` | `198/284 (0.536)` | Yes | `0.894 @ 131923` |
| `short_rnd_13` | 6 | `0.994448` | `0.1875` | `5857/13 (0.315)` | `13/5857 (0.092)` | Yes | `0.948 @ 12382` |
| `short_rnd_25` | 5 | `0.994666` | `0.2147` | `198/11 (0.114)` | `11/198 (0.188)` | Yes | `1.024 @ 60865` |
| `short_rnd_26` | 8 | `0.997312` | `0.1075` | `198/11 (0.049)` | `11/198 (0.017)` | Yes | `0.565 @ 60748` |
| `med_rnd_3` | 38 | `0.996801` | `0.1303` | `973/1095 (0.223)` | `1095/973 (0.018)` | Yes | `0.741 @ 44444` |

## 3. Worst-Cosine Cases (All Top-1 Matched)

| Case | Len | Cosine | MAE | Top-1 (Helix/Ref) | Worst abs err @ vocab |
|---|---:|---:|---:|---|---|
| `structured_4` | 21 | `0.989119` | `0.3129` | `39814/39814` (match) | `2.037 @ 26939` |
| `structured_2` | 19 | `0.992171` | `0.4502` | `17/17` (match) | `2.427 @ 65309` |
| `structured_1` | 21 | `0.993564` | `0.2927` | `641/641` (match) | `1.249 @ 113358` |

## 4. Controlled Ablations

### A. Bit-exact Thread and Batch Invariance
Across `short_rnd_13`, `structured_4`, and `structured_0` (`L=28` canonical chat prompt):
- `1T`, `2T`, `4T`, and `batch=16` vs `batch=64` all produced **`diff_def = 0.000000`** (bit-exact identical logits).

### B. Path Comparisons vs `default` (`vnni`, `p16`, `f16` KV, `online`, `2T`, `b64`)

| Config | `short_rnd_13` cos / t1 | `structured_4` cos / t1 | `structured_0` cos / t1 |
|---|---|---|---|
| `default` (`vnni+p16+f16+online`) | `0.994448` / `13/5857` | `0.989119` / `39814/39814` | `0.996796` / `785/785` |
| `--no-repack` | `0.990657` / `13/5857` | `0.984445` / `39814/39814` | `0.995624` / `785/785` |
| `--kv-type f32` | `0.992298` / `5857/5857` | `0.992527` / `8420/39814` | `0.996785` / `785/785` |
| `--attn standard` | `0.997154` / `13/5857` | `0.991285` / `8420/39814` | `0.995578` / `785/785` |
| `--kv-type f32 --attn standard` | `0.996211` / `13/5857` | `0.989926` / `8420/39814` | `0.996653` / `785/785` |
| `--kernel avx2-i8` | `0.990844` / `13/5857` | `0.994652` / `8420/39814` | `0.996533` / `1249/785` |
| `--kernel avx2-f32` | `0.993988` / `13/5857` | `0.996076` / `8420/39814` | `0.996532` / `785/785` |

## 5. Root Cause: Discrete `Q8_K` Step Amplification (Not an Attention or `p16` Bug)

To distinguish a real kernel bug from chaotic rounding amplification, two direct isolation experiments were run:

1. **Single-token (`L=1`) isolation (`single_5000`, `single_50000`):**
   - `p16 vs norepack`: **`max = 0.000000, mae = 0.000000`** (bit-exact)
   - `online vs standard`: **`max = 0.000000, mae = 0.000000`** (bit-exact)
   - `f16 vs f32 kv`: `max = 0.160475 – 0.221320`
   - `vnni vs avx2-i8`: `max = 0.020726` (`single_5000`) / `0.834939` (`single_50000`)
   - `vnni vs avx2-f32`: `max = 1.839227 – 1.863266`

2. **`online` vs `standard` attention under `f32` KV (`L=2, 3, 6` — all within one `TILE=64`):**

| Prompt | `vnni` (`Q8_K` integer activations) | `avx2-f32` (continuous F32 activations) |
|---|---|---|
| `L=2` | `max = 0.000003` (`mae = 0.000000`) | `max = 0.000043` (`mae = 0.000007`) |
| `L=3` | `max = 0.776842` (`mae = 0.140126`) | `max = 0.000019` (`mae = 0.000003`) |
| `L=6` (`short_rnd_13`) | `max = 0.842826` (`mae = 0.135199`) | `max = 0.000025` (`mae = 0.000003`) |

**Conclusion:** `online` and `standard` attention agree to **`~2.5e-5`** under continuous F32 activations (`avx2-f32`). Under `Q8_K` integer activation quantization (`vnni` / `avx2-i8`), a `~1e-6` floating-point ordering change (such as `(p / l) * v` vs `(p * v) / l` or `f16` KV rounding) occasionally flips a quantized activation across a discrete `±1` `lrintf` step in an early layer. Through 28 layers of `Qwen3-0.6B` (RMSNorm + SwiGLU + `Q4_K_M`/`Q6_K`), that discrete step cascades into a `0.5–1.5` logit perturbation — producing the exact `0.989–0.999` cosine range and swapping only near-tie top-1/top-2 pairs (max reference margin `0.315`). No correctness bug was found in `p16`, `online` attention, threading, or batching.

Note: exact parity vs `llama.cpp` is not claimed — only transparent logit-level comparison. Switching `Q8_K` rounding to match `ggml`'s exact tie-breaking or keeping F32 activations in sensitive layers would be required to push `cos` closer to `0.9999+`.
