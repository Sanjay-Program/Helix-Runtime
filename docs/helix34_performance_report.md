# Helix 3.4 — Performance Report

**Host:** Intel Core i3-1125G4 (Tiger Lake-LP, 4C/8T, `7.4 GiB` RAM, Fedora Linux 43, GCC `15.3.1`, `powersave` governor)  
**CPU Regime:** `1.94–2.00 GHz` (`host_before/after` logged in raw JSON; matched back-to-back with `llama-bench` `009a11332`)  
**Model:** `Qwen3-0.6B-Q4_K_M.gguf` (`461.8 MiB`, SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`)  
**Raw JSON:** [helix34_results.json](../benchmarks/results/helix34_results.json)

## 1. Output-Head & Matmul Optimization (`HELIX_PROFILE=1`, `4T`, `tg128`, `~2.00 GHz`)

Removing redundant manual `_mm_prefetch` instructions in `gemv_q4k_p16` and `gemv_q6k_p16_dst` (`src/gguf/qwen_quant_p16.c`) lets Tiger Lake-LP's hardware stream prefetcher drive DRAM bandwidth directly:

| Phase | Helix 3.3 (`40.70 tok/s`) | **Helix 3.4 (`45.04 tok/s`)** | Change |
|---|---:|---:|---:|
| `head` (`output.weight`, `Q6_K`) | `935.61 ms` | **`825.56 ms`** | **`-11.8%`** |
| `gu` (`gate+up`, `Q4_K`) | `736.08 ms` | **`666.65 ms`** | **`-9.4%`** |
| `qkv` (`Q4_K`) | `534.16 ms` | **`470.60 ms`** | **`-11.9%`** |
| `d` (`down`, `Q4_K`/`Q6_K`) | `472.05 ms` | **`408.34 ms`** | **`-13.5%`** |
| `attn + rope + kv` | `291.74 ms` | **`265.15 ms`** | `-9.1%` |
| `o` (`attn_output`, `Q4_K`) | `241.21 ms` | **`219.56 ms`** | `-9.0%` |
| `silu + q8` | `44.75 ms` | `37.42 ms` | `-16.4%` |
| `norm + q8` | `29.59 ms` | `25.02 ms` | `-15.5%` |
| **Total (`128` decode steps)** | **`3285.20 ms`** | **`2918.30 ms`** | **`-11.2%` (`+10.7%` tok/s)** |

## 2. Same-Session Comparison vs `llama-bench` (`009a11332`, `ctx=512`, `f16` KV)

| Threads | Test | **Helix 3.4** median | `llama-bench` (`r=3`) | **Helix 3.4 / `llama.cpp`** |
|---|---|---:|---:|---:|
| **1T** | `pp32` (`b32`) | **`112.65`** tok/s | `57.15 ± 0.67` | **`1.97×`** |
| **1T** | `pp128` (`b64`) | **`106.02`** tok/s | `59.58 ± 0.73` | **`1.78×`** |
| **1T** | `tg64` | **`29.02`** (`28.46–29.20`) | `18.63 ± 0.13` | **`1.56×`** |
| **2T** | `pp32` (`b32`) | **`218.43`** tok/s | `102.05 ± 1.14` | **`2.14×`** |
| **2T** | `pp128` (`b64`) | **`212.64`** tok/s | `114.41 ± 1.81` | **`1.86×`** |
| **2T** | `tg64` | **`44.12`** (`43.03–44.74`) | `31.84 ± 0.67` | **`1.39×`** |
| **2T** | `tg128` | **`41.98`** tok/s | `31.25 ± 1.05` | **`1.34×`** |
| **4T** | `pp32` (`b32`) | **`253.49`** tok/s | `179.51 ± 4.37` | **`1.41×`** |
| **4T** | `pp128` (`b64`) | **`370.34`** tok/s | `180.98 ± 28.09` | **`2.05×`** *(note wide ref stddev)* |
| **4T** | `tg64` | **`47.06`** (`45.17–49.42`) | `38.70 ± 1.00` | **`1.22×`** |
| **4T** | `tg128` | **`42.61`** tok/s | `39.71 ± 0.82` | **`1.07×`** |

- **`4T` `pp512` (`--attn online`, `ctx=1024`, `b64`):** `pp = 210.45 tok/s`, `tg = 28.35 tok/s`, `peak_rss = 536.4 MiB`.
- **`2T` `--no-repack`:** `pp32 = 53.05 tok/s`, `tg64 = 26.69 tok/s`, `peak_rss = 412.1 MiB`.

## 3. Adaptive Speculative Decoding (`4T`, `max_tok=96`, all `exact=True`)

| Workload | Ordinary | **Adaptive (`--spec-adaptive`)** | Fixed (`--spec-fixed`) | Accept Rate | Backoffs |
|---|---:|---:|---:|---:|---:|
| `source_code` | `43.15` | `58.89` (`1.36×`) | **`63.28` (`1.47×`)** | `49.5%` | `2` |
| `repetitive` | `47.06` | **`79.49` (`1.69×`)** | `64.51` (`1.37×`) | `56.5%` | `1` |
| `natural_prose` | `48.86` | `45.59` (`0.93×`) | `44.90` (`0.92×`) | `20.0%` | `1` *(down from 3 in 3.3)* |
| `structured_json` | `35.47` | **`88.12` (`2.48×`)** | `77.51` (`2.19×`) | `55.4%` | `0` |
| `random_tokens` | `43.03` | **`49.44` (`1.15×`)** | `46.07` (`1.07×`) | `44.9%` | `0` |
| `repeated_chat` | `45.15` | `74.79` (`1.66×`) | **`89.53` (`1.98×`)** | `72.9%` | `1` |

*Honest note:* Exponential backoff reduced `natural_prose` backoffs (`3 → 1`) and beat `--spec-fixed` on `4/6` workloads, peaking at **`88.12 tok/s (2.48×)`** on `structured_json`, while slightly over-cooling `repeated_chat` and `source_code` after single early dips. No universal speedup is claimed.
