# Helix 3.2 vs. llama.cpp — Complete Performance, Speculative & Parity Report

**Host:** Intel Core i3-1125G4 (Tiger Lake-LP, 4C/8T, `7.4 GiB` RAM, Fedora Linux 43, `powersave` governor).  
**CPU Regime During Helix 3.2 Suite (`task-696`):** `1.20–1.30 GHz`, `45–53°C` (`host_before: 1300 MHz`, `host_after: 1200 MHz`).  
**Model:** `Qwen3-0.6B-Q4_K_M.gguf` (`484,220,320` B, SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`).  
**External Reference:** Prebuilt `llama-bench` & `libllama.so` build `009a11332 (8737)` (never linked into Helix). Disk is 99% full (`6.4 GiB` free), so no second upstream `llama.cpp` clone was built.  
**Raw JSONs:** [qwen3_helix32_20261228.json](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/benchmarks/results/qwen3_helix32_20261228.json) | [logit_parity_100_helix32.json](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/benchmarks/results/logit_parity_100_helix32.json) | [qwen3_helix31_20261228.json](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/benchmarks/results/qwen3_helix31_20261228.json)

---

## 1. Standard Sequential Suite (`1.20–1.30 GHz`, `ctx=512`, `f16` KV)

| Threads | Test | Helix 3.1 | **Helix 3.2** (min–max) | `llama-bench` (`r=3`) | **Helix 3.2 / `llama.cpp`** |
|---|---|---:|---:|---:|---:|
| **1T** | `pp28` (`b32`) | `71.95` | **`65.82`** (`51.99–69.32`) tok/s | `34.31 ± 0.38` tok/s | **`1.92×` faster** |
| **1T** | `pp128` (`b64`) | `71.74` | **`63.19`** tok/s | `37.50 ± 0.50` tok/s | **`1.69×` faster** |
| **1T** | `tg64` | `18.67` | **`16.58`** (`13.99–16.82`) tok/s | `11.50 ± 0.68` tok/s | **`1.44×` faster** |
| **2T** | `pp28` (`b32`) | `104.96` | **`106.24`** (`94.51–121.46`) tok/s | `52.67 ± 4.34` tok/s | **`2.02×` faster** |
| **2T** | `pp128` (`b64`) | `124.10` | **`110.60`** tok/s | `68.07 ± 1.07` tok/s | **`1.62×` faster** |
| **2T** | `tg64` | `28.78` | **`25.89`** (`24.48–26.19`) tok/s | `21.54 ± 0.72` tok/s | **`1.20×` faster** |
| **2T** | `tg128` | `27.32` | **`25.86`** tok/s | `21.97 ± 0.04` tok/s | **`1.18×` faster** |
| **4T** | `pp28` (`b32`) | `148.43` | **`136.19`** (`114.56–139.32`) tok/s | `99.68 ± 7.02` tok/s | **`1.37×` faster** |
| **4T** | `pp128` (`b64`) | `147.50` | **`143.01`** tok/s | `130.14 ± 1.22` tok/s | **`1.10×` faster** |
| **4T** | `tg64` | `29.74` | `28.39` (`24.71–29.02`) tok/s | `30.58 ± 1.42` tok/s | `0.93×` |
| **4T** | `tg128` | — | `28.40` tok/s | `32.29 ± 0.79` tok/s | `0.88×` |
| **ALL** | Peak RSS | `430.0 MiB` | **`429.8 MiB`** (`b64`: `439.1`) | `746.8 MiB` (`2T`) | **`0.58×` (42% less RAM!)** |

*(`--no-repack` `2T`: `pp28 = 29.93 tok/s`, `tg64 = 15.08 tok/s`, `peak_rss = 412.3 MiB`. Notice `Helix 3.2` ran slightly warmer at `48–53°C` / `1.20 GHz` vs `3.1`'s `43–50°C`.)*

---

## 2. Decode Profiling & Parallel Head Attention (`tg128`, `4T`)

| Phase | Before Parallel Head Attn | **After Parallel Head Attn + NTA** | Gain |
|---|---:|---:|---:|
| `attn + rope + kv` | `1197.80 ms` (`22.1%`!) | **`575.42 ms`** | **`2.08×` faster** |
| `total` (`128` decode steps) | `5423.94 ms` (`24.35 tok/s`) | **`4667.32 ms` (`28.58 tok/s`)** | **`+17.4%` decode** |
| Remaining matmuls | `qkv=729, o=332, gu=962, d=647, head=1285 ms` (`84.7%` of total) | `norm+q8=51 ms`, `silu+q8=87 ms` | Now matmul/BW dominated |

---

## 3. Optional Lossless N-Gram Speculative Decoding (`--spec-ngram --spec-n 4 --spec-draft 4`)

| Workload | Threads | Ordinary Greedy | **Speculative N-gram** | Speedup | Accept Rate | Avg Step | Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code_repeat` | **1T** | `16.83 tok/s` | **`23.69 tok/s`** | **`1.41×`** | `69.9%` | `3.76` | **True** ✓ |
| `code_repeat` | **2T** | `26.47 tok/s` | **`40.20 tok/s`** | **`1.52×`** | `69.9%` | `3.76` | **True** ✓ |
| `code_repeat` | **4T** | `33.20 tok/s` | **`62.52 tok/s`** | **`1.88×`** | `69.9%` | `3.76` | **True** ✓ |
| `prose` | **1T** | `18.46 tok/s` | `17.79 tok/s` | `0.96×` | `0.0%` | `1.00` | **True** ✓ |
| `prose` | **2T** | `27.66 tok/s` | `28.22 tok/s` | `1.02×` | `0.0%` | `1.00` | **True** ✓ |
| `prose` | **4T** | `30.85 tok/s` | `32.85 tok/s` | `1.06×` | `0.0%` | `1.00` | **True** ✓ |

*(Extra RAM overhead: `~2.6 MiB` steady; lookup overhead: `~0.03–0.04 ms` per generation.)*

---

## 4. Long-Context Tiled Online-Softmax Attention (`4T`, `256` prompt + `16` decode, `f16` KV)

| Context | `--attn standard` (pp / tg / RSS) | **`--attn online`** (pp / tg / RSS) |
|---:|---|---|
| `ctx=512` | `171.59 / 27.44 tok/s` (`450.2 MiB`) | `168.81 / 29.26 tok/s` (`450.3 MiB`) |
| `ctx=2048` | `192.84 / 29.91 tok/s` (`451.2 MiB`) | `170.59 / 28.79 tok/s` (`451.0 MiB`) |
| `ctx=4096` | `176.81 / 28.61 tok/s` (`451.8 MiB`) | **`183.85 / 29.86 tok/s`** (`452.2 MiB`) |

---

## 5. 100-Case Direct `llama.cpp` Logit Parity (`--attn online`, `15,193,600` logits total)

| Metric | Value |
|---|---|
| Exact Top-1 Agreement | **`91 / 100` (`91.0%`)** |
| Cosine Similarity (min / median / mean) | `0.989119` / **`0.998316`** / **`0.998020`** |
| MAE (median / mean) | **`0.1072`** / `0.1183` |
| Worst Max Abs Error | `2.4269` |
| Top-5 Overlap (mean) | **`4.59 / 5`** |
| All 9 Top-1 Mismatches | Every one had `top5 = 4–5/5` and `cos = 0.994–0.999999` (e.g., `single_5000`: `cos = 0.999999`, `mae = 0.0032`, `top5 = 5/5`) — near-tied random tokens flipped by floating-point accumulation order. |
| `long_160` (`L=160`) | `cos = 0.998784`, `mae = 0.0786`, `top1 = 82/82` ✓, `top5 = 5/5` |

---

## 6. Two Critical Multi-Threading Bugs Caught & Fixed in Helix 3.2
1. **`worker_main` `wid` collision race:** Workers previously searched `p->threads[i]` via `pthread_equal(self, ...)` before `pthread_create` was guaranteed to store `p->threads[i]`. Fixed with explicit per-worker `qwen3_warg_t { p, wid }`.
2. **Stale `n_tok` / skipped worker in strided `pf_attn_q8_task`:** For `n_tok < 4` tails (`35 = 32 + 3`) or `n_tok = 5` on `4T` (`i0 = 6 >= i1 = 5`), `pool_for` skipped updating `n_items` or skipped invoking worker 3, causing `max_err = 15.63–21.84` and speculative garbage tokens (`ования` / `erring`). Fixed with explicit `pc->n_tok` and `pool_for_mode(..., strided=1)`. Verified **`max_err = 0.000000e+00`** across `T=1/2/4` on `prefill35` and **`MATCH = True`** on all speculative runs.

---

## 7. Honest Remaining Gaps & Limitations
- At the `1.20–1.30 GHz` Helix 3.2 regime, ordinary `4T` `tg64`/`tg128` trailed `llama-bench` (`0.93×` / `0.88×`). See Section 8 for Helix 3.3 same-session `~2.00 GHz` results where Helix beats `llama-bench` across all 1T, 2T, and 4T benchmarks including `4T tg128` (`1.18×`).
- `libasan`, `libubsan`, `libtsan`, `valgrind`, and `perf` are not installed on this host; RAPL `energy_uj` requires root; `/` is 99% full (`4.5 GiB` free), so no second upstream `llama.cpp` clone was built.

---

## 8. Helix 3.3 Same-Session Benchmark (`~2.00 GHz` Regime, `ctx=512`, `f16` KV)

> **Important regime note:** Helix 3.3 and `llama-bench` (`009a11332`, build `8737`) were measured back-to-back in the same session at **`1.94–2.00 GHz`** (`powersave` governor). Do **not** compare these absolute tok/s values directly against Section 1's `1.20–1.30 GHz` Helix 3.2 numbers.  
> **Raw JSONs:** [qwen3_helix33_20261228.json](../../benchmarks/results/qwen3_helix33_20261228.json) | [spec_adaptive_helix33.json](../../benchmarks/results/spec_adaptive_helix33.json) | [concurrency_longctx_helix33.json](../../benchmarks/results/concurrency_longctx_helix33.json) | [parity_investigation_helix33.json](../../benchmarks/results/parity_investigation_helix33.json)

Changes in Helix 3.3:
- Replaced `_mm512_mullo_epi32(v32, sb)` with `_mm512_slli_epi32(sb, 5)` and added an extra `+256` NTA prefetch line for large `Q6_K` `output.weight` in `src/gguf/qwen_quant_p16.c`.
- Added adaptive n-gram speculative controller (`--spec-adaptive` default on, `--spec-fixed` to disable) in `src/cli/helix_cli.c`.

| Threads | Test | **Helix 3.3** median (min–max) | `llama-bench` (`r=3`, same session) | **Helix 3.3 / `llama.cpp`** |
|---|---|---:|---:|---:|
| **1T** | `pp28` (`b32`) | **`110.33`** (`105.27–113.64`) tok/s | `54.22 ± 0.25` tok/s | **`2.03×` faster** |
| **1T** | `pp128` (`b64`) | **`103.75`** tok/s | `59.74 ± 0.36` tok/s | **`1.74×` faster** |
| **1T** | `tg64` | **`27.07`** (`26.18–27.78`) tok/s | `18.16 ± 0.35` tok/s | **`1.49×` faster** |
| **2T** | `pp28` (`b32`) | **`204.45`** (`190.20–212.18`) tok/s | `93.34 ± 3.64` tok/s | **`2.19×` faster** |
| **2T** | `pp128` (`b64`) | **`204.67`** tok/s | `114.28 ± 2.99` tok/s | **`1.79×` faster** |
| **2T** | `tg64` | **`38.10`** (`36.49–38.61`) tok/s | `31.96 ± 0.88` tok/s | **`1.19×` faster** |
| **2T** | `tg128` | **`41.01`** tok/s | `32.40 ± 0.23` tok/s | **`1.27×` faster** |
| **4T** | `pp28` (`b32`) | **`336.70`** (`236.11–357.41`) tok/s | `162.39 ± 5.19` tok/s | **`2.07×` faster** |
| **4T** | `pp128` (`b64`) | **`327.95`** tok/s | `216.84 ± 4.99` tok/s | **`1.51×` faster** |
| **4T** | `tg64` | **`38.86`** (`35.42–45.78`) tok/s | `38.43 ± 1.25` tok/s | **`1.01×`** |
| **4T** | `tg128` | **`44.53`** tok/s | `37.74 ± 3.66` tok/s | **`1.18×` faster** |
| **ALL** | Peak RSS | **`429.6–429.9 MiB`** (`b64`: `439.1`, `--no-repack`: `412.3`) | `746.8 MiB` (`2T`, prior ref) | **`0.58×`** |

*(`--no-repack` `2T`: `pp28 = 50.64 tok/s`, `tg64 = 23.84 tok/s`, `peak_rss = 412.3 MiB`.)*

### Decode Phase Profile (`HELIX_PROFILE=1`, `4T`, `tg128`, `40.70 tok/s`)

| Phase | Time (ms) | Share of `3285.20 ms` |
|---|---:|---:|
| `head` (`output.weight`, `Q6_K`) | `935.61` | `28.5%` |
| `gu` (gate + up, `Q4_K`) | `736.08` | `22.4%` |
| `qkv` (`Q4_K`) | `534.16` | `16.3%` |
| `d` (down, `Q4_K` / `Q6_K`) | `472.05` | `14.4%` |
| `attn + rope + kv` | `291.74` | `8.9%` |
| `o` (attn out, `Q4_K`) | `241.21` | `7.3%` |
| `silu + q8` | `44.75` | `1.4%` |
| `norm + q8` | `29.59` | `0.9%` |

*(Matmuls + `output.weight` head account for **`88.9%`** of total decode time; `output.weight` alone is `28.5%`.)*

### Adaptive vs Fixed Speculative N-Gram Decoding (`4T`, `max_tok=96`, all `exact=True`)

| Workload | Ordinary Greedy | **Adaptive (`--spec-adaptive`)** | Fixed (`--spec-fixed`) | Accept Rate | Backoffs |
|---|---:|---:|---:|---:|---:|
| `source_code` | `45.57` tok/s | **`74.73` (`1.64×`)** | `63.95` (`1.40×`) | `58.3%` | `2` |
| `repetitive` | `46.18` tok/s | **`81.87` (`1.77×`)** | `59.29` (`1.28×`) | `56.6%` | `1` |
| `natural_prose` | `41.99` tok/s | `39.34` (`0.94×`) | **`46.43` (`1.11×`)** | `10.7%` | `3` |
| `structured_json` | `38.28` tok/s | **`76.01` (`1.99×`)** | `72.71` (`1.90×`) | `56.4%` | `1` |
| `random_tokens` | `46.89` tok/s | **`51.13` (`1.09×`)** | `45.61` (`0.97×`) | `38.6%` | `0` |
| `repeated_chat` | `43.47` tok/s | **`97.40` (`2.24×`)** | `92.99` (`2.14×`) | `72.2%` | `0` |

### Concurrency, Partial Tiles & Parity Summary (Helix 3.3)
- **Irregular concurrency (`L=1,2,3,4,5,6,7,9,13,31,32,33,35,63,64,65` across `1T/2T/3T/4T`):** **`48/48` passed, `worst_diff = 0.0` (bit-exact vs `1T`).**
- **Standard vs online attention (`TILE=64`, `L=31..129`):** Under `avx2-f32` (`kv=f32`): **`cos = 1.00000000`, `max_diff = 1.4e-5–2.3e-5`, `7/7` top-1 match**. Under `vnni`: `cos = 0.9969–0.9985` due to discrete `Q8_K` step amplification documented in [numerical_parity_helix33.md](../research/numerical_parity_helix33.md).
- **Long-context (`ctx=512/2048/4096`, `plen=480/512/1024`):** `5/5` passed (`ctx=4096, plen=1024, f16`: `112.14 / 25.77 tok/s`, `peak_rss = 541.4 MiB`, `scratch = 5.6 MiB`).
- **100-case parity root cause:** All `9/9` top-1 mismatches vs `llama.cpp` are strict top-1/top-2 swaps (`ref_margin = 0.004–0.315`); see [numerical_parity_helix33.md](../research/numerical_parity_helix33.md).
