# Helix 3.4 — Initial Repository, Hardware, Disk & Bottleneck Audit

**Branch:** `feat/helix34-multimodel` (branched from `feat/qwen3-gguf-cpu` @ `85410b7`)  
**Date:** 2026-12-28  

## 1. Host Environment & Resource Limits

| Component | Measured Value |
|---|---|
| OS / Kernel | Fedora Linux 43, kernel `7.3.6-100.fc43.x86_64` |
| CPU | Intel Core i3-1125G4 (Tiger Lake-LP, 4C / 8T, `2.00 GHz` base) |
| Caches | L1d `192 KiB` (4×), L2 `5 MiB` (4×), L3 `8 MiB` (1×) |
| SIMD Flags | `avx2`, `fma`, `f16c`, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512_vnni`, `avx512vbmi` (runtime-checked via CPUID+XCR0) |
| Governor / Temps | `powersave`, `46–49°C` idle (`775 MHz` idle) |
| RAM | `7.4 GiB` total, **`2.6 GiB` available**, `2.1 GiB` swap used (`7.4 GiB` swap total) |
| Disk `/` | `475 GiB` total, `460 GiB` used, **`9.4 GiB` free (99% used)** |
| Disk `/tmp` | `3.7 GiB` `tmpfs` (`98 MiB` used) |
| Compiler / Build | GCC `15.3.1`, CMake `3.31.11` |
| Sanitizers / Profilers | `valgrind`, `perf`, `libasan`, `libubsan`, `libtsan` **not installed** |
| Models on Disk | `models/qwen3-0.6b/model.gguf` (`484,220,320` B, SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`) |

## 2. Security Finding (Action Recommended)
- **Embedded credential in Git remote:** `git remote get-url origin` contains an embedded credential (`https://<REDACTED>@github.com/Sanjay-Program/Helix-Runtime.git`). **Recommendation:** rotate that PAT on GitHub and migrate to SSH or the `gh` credential helper. No credential value is printed or committed anywhere.

## 3. Baseline Verification (Stage B)
- `ctest --test-dir /tmp/bdna-baseline --output-on-failure --parallel 1`: **`17/17` passed (`1.59 s`)**
- `python3 tests/test_helix31_robust.py`: **`9/9` passed**
- Prior Helix 3.3 `4T` `tg128` profile (`3285.20 ms`):
  - `head` (`output.weight`, `Q6_K`): **`935.61 ms` (`28.5%`)**
  - `gu` (`gate+up`, `Q4_K`): **`736.08 ms` (`22.4%`)**
  - `qkv` (`Q4_K`): **`534.16 ms` (`16.3%`)**
  - `d` (`down`, `Q4_K`/`Q6_K`): **`472.05 ms` (`14.4%`)**
  - `attn + rope + kv`: `291.74 ms` (`8.9%`)
  - `o` (`attn_output`, `Q4_K`): `241.21 ms` (`7.3%`)
  - `silu + q8`: `44.75 ms` (`1.4%`)
  - `norm + q8`: `29.59 ms` (`0.9%`)

## 4. Key Architectural Gaps Identified
1. **Model-family hardcoding:** `bdna_qwen3_load` checks only `strcmp(arch, "qwen3") == 0` and assumes Q/K RMSNorm is always present, with no structured architecture descriptor/registry for `qwen3` variants (including tied embeddings on `Qwen3-1.7B`/`4B` vs untied on `0.6B`/`8B`!) or `qwen2` (`Qwen2.5`) biases/optional Q/K norms.
2. **Pre-allocated max-context KV-cache:** `k_cache` and `v_cache` allocate `n_layers * ctx_size * kv_dim` eagerly even when a run only uses 64 tokens. On larger models (`Qwen3-4B`: 36 layers, `kv_dim=1024`, `f16` KV at `ctx=4096` = **`576 MiB`**), eager allocation wastes hundreds of MiB of RSS.
3. **No OS available-RAM headroom check:** `--memory-limit-mb` only checks caller-provided limits; there is no `/proc/meminfo` `MemAvailable` guard or pre-load estimator for `1.7B/4B/8B`.
4. **Output head (`Q6_K` `output.weight`) prefetch & streaming:** `gemv_q6k_p16_dst` prefetches only bytes `0` and `256` of a `13.5 KiB` (`4 × 3,392 B`) panel (`212` cache lines), leaving `>95%` of the panel unprefetched.
5. **Tied embedding `p16` support:** On models where `output.weight` is absent (`tied_embeddings == 1`, e.g., `Qwen3-1.7B` / `Qwen3-4B` in some GGUF exports), `token_embd.weight` is `Q6_K` or `Q4_K` — verify `output_p16` handles tied embeddings cleanly without double-repacking or double-releasing mmap pages!
6. **Adaptive speculative decoding on low-acceptance prose:** In Helix 3.3, `natural_prose` dipped to `0.94×` (`acc=10.7%`, `bo=3`) because `cooldown=4` was too short to suppress useless lookups/verifies during prolonged low-acceptance prose, and `--spec-adaptive` did not track exponential backoff or verify-vs-single-token cost.
7. **CLI flags:** `--model-info` and `--benchmark` aliases requested for Helix 3.4 are not yet wired (currently `inspect` and `benchmark` subcommands exist).
8. **Code size audit:** Total native GGUF + CLI + headers = **`7,542` lines** of clean C17 with zero external LLM library linkage.

## 5. Feasibility of Larger Qwen3 Models on This Host (`2.6 GiB` Available RAM)
No models were downloaded (authorization required). Estimated `Q4_K_M` footprints:

| Model | Est. GGUF Size | F16 KV @ `ctx=2048` | F16 KV @ `ctx=512` | Safe on `7.4 GiB` / `2.6 GiB` avail? |
|---|---:|---:|---:|---|
| `Qwen3-0.6B` (on disk) | `462 MiB` | `224 MiB` | `56 MiB` | **Yes** (`~430 MiB` RSS) |
| `Qwen3-1.7B` | `~1.05–1.28 GiB` | `~224 MiB` | `~56 MiB` | **Yes (tight)** — prefer `--no-repack` + dynamic KV |
| `Qwen3-4B` | `~2.5 GiB` | `~288 MiB` | `~72 MiB` | **Borderline / swaps** with `2.6 GiB` avail; needs host RAM freed |
| `Qwen3-8B` | `~5.0 GiB` | `~288 MiB` | `~72 MiB` | **Unsafe** — exceeds `2.6 GiB` available and tight vs `7.4 GiB` total |
