# Helix Runtime 4.3 — True Continuous Batching Validation Report

**Date:** 2026-12-29  
**Version:** `4.3.0-alpha.1` (`HELIX_ABI_VERSION=1`)  
**Base Commit:** `main` @ `827fcab` *(uncommitted working tree; no commit, push, merge, tag, or release performed)*  
**Host:** Intel Core i3-1125G4 (4C/8T, `7.4 GiB` RAM, Fedora Linux 43, GCC `15.3.1`, `powersave` governor `1.31 GHz → 0.67 GHz`)  
**Raw Benchmark JSON:** `benchmarks/results/helix43_batch_vs_serial.json`

## 1. Summary

True iteration-level **multi-sequence continuous batching** is now implemented directly inside `src/gguf/qwen3.c` (`bdna_qwen3_seq_t` + `bdna_qwen3_step_batch`), orchestrated by `src/platform/helix_batch_engine.{h,c}`, and wired into `helix-server` (replacing `gen_mu` turn serialization by default; `--serial` retained strictly for reproducible apples-to-apples comparisons).

- All active sequences share **one weight read per layer** via `project_batch()` (`p16` AVX-512 VNNI / AVX2 / scalar GEMM kernels).
- Mixed chunked prefill + active decode run together in the same forward pass.
- Every sequence owns isolated, dynamically sized, **zero-on-free** K/V buffers (`(tenant_id, req_id)` tagged).
- Single-request APIs (`bdna_qwen3_forward`, `bdna_qwen3_prefill`, `bdna_qwen3_prefill_logits`) remain intact and unchanged.

## 2. Numerical Parity & Correctness (`tests/test_continuous_batch.c`)

Tested live on `models/qwen3-0.6b/model.gguf` (`4` distinct prompts with different lengths `20/22` and output lengths `3/4/8/12`, `4T`, `f16` KV, `online` attention):

| Sequence | Prompt Tokens | Logit Cosine vs Single-Req Ref | Ref Top-1 | Batched Top-1 | Greedy Tokens Exact Match |
|---|---:|---:|---:|---:|---|
| `seq=0` | `20` | **`1.000000`** | `17` | `17` | **`8/8` exact** |
| `seq=1` | `22` | **`1.000000`** | `52854` | `52854` | **`3/3` exact** |
| `seq=2` | `20` | **`1.000000`** | `334` | `334` | **`4/4` exact** |
| `seq=3` | `22` | **`1.000000`** | `785` | `785` | **`12/12` exact** |

- Duplicate `(seq, pos)` batch validation guard: **PASS** (`BDNA_ERR_INVALID`).
- Cancellation + KV reclamation: **`kv_bytes_active = 0`**, `active_seqs = 0`, `peak_kv = 16,973,824 B` (`16.2 MiB`), `batches = 14`, `tokens = 110`, `max_batch = 32`.

## 3. Real Bug Caught & Fixed During Validation

- **`seq_attn_q8_task` strided-loop guard (`src/gguf/qwen3.c`):** `pool_for_mode()` executes single-threaded (`wid=0`) whenever `n_items < 4`. When `seq=1` finished and active batch dropped from `4` to `3`, the strided loop `t = wid; t < n_tok; t += n_thr` skipped `t=1` and `t=2`. Adding `if (n_thr <= 1 || sc->n_tok < 4)` restored `4/4` exact bit-level greedy parity and `cos = 1.000000`.

## 4. Matched Benchmark: Helix 4.2 Serial vs Helix 4.3 Continuous Batching

`Qwen3-0.6B-Q4_K_M`, 4 threads, `ctx=512`, `f16` KV, mixed prompt/output lengths (`32–48` output tokens), `--max-batch-seqs 8`:

| Concurrency | Mode | Aggregate tok/s | Speedup | Per-Req Mean tok/s | TTFT P50 / P95 (ms) | Latency P50 / P95 / P99 (ms) | Peak RSS (MiB) | Peak Seq KV (MiB) | Batches / Max Batch | KV After |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | Serial | `28.76` | — | `28.87` | `184.7 / 184.7` | `1662.9 / 1662.9 / 1662.9` | `428.5` | `0.0` | `—` | `0` |
| `c=1` | **Batched** | **`30.08`** | **`1.05×`** | **`30.10`** | **`163.4 / 163.4`** | **`1594.8 / 1594.8 / 1594.8`** | **`419.8`** | `8.20` | `59 / 8` | `0` |
| `c=2` | Serial | `30.77` | — | `22.00` | `148.0 / 1693.0` | `1515.0 / 2598.0 / 2598.0` | `429.5` | `0.0` | `—` | `0` |
| `c=2` | **Batched** | **`40.48`** | **`1.32×`** | **`22.84`** | **`183.0 / 239.0`** | **`1498.0 / 1975.3 / 1975.3`** | `436.6` | `14.77` | `109 / 16` | `0` |
| `c=4` | Serial | `29.96` | — | `15.25` | `3221.0 / 4338.1` | `4126.0 / 5470.0 / 5470.0` | `433.3` | `0.0` | `—` | `0` |
| `c=4` | **Batched** | **`61.83`** | **`2.06×`** | **`17.91`** | **`662.0 / 662.7`** | **`2609.0 / 2649.6 / 2649.6`** | `435.5` | `31.28` | `161 / 32` | `0` |
| `c=8` | Serial | `30.76` | — | `10.46` | `5275.0 / 8851.8` | `5928.0 / 9964.5 / 9964.5` | `437.6` | `0.0` | `—` | `0` |
| `c=8` | **Batched** | **`73.43`** | **`2.39×`** | `10.34` | **`993.0 / 1103.5`** | **`3673.0 / 4178.1 / 4178.1`** | `442.1` | `62.34` | `215 / 32` | `0` |

## 5. Regression & Robustness Results

| Suite | Status | Notes |
|---|---|---|
| CMake Release build (`-j2`) | **PASS** | Zero warnings across all Helix 4.3 sources & tests |
| CTest | **PASS (`22/22`, `2.80 s`)** | Includes new `continuous_batch` test |
| `tests/test_server.py` (Helix 4.1 security/concurrency) | **PASS (`9/9`)** | `4`-client concurrent `P95` improved from `1653 ms` (4.2) → **`1194 ms`** (4.3) |
| `tests/test_helix42_e2e.py` (Ollama + OpenAI SDK + CLI) | **PASS (`11/11`)** | Real Python `openai 2.53.0` SDK + multi-turn chat verified on continuous batching |
| Abrupt client disconnect mid-stream | **PASS** | KV reclaimed to `0` bytes; server stayed healthy |
| `tests/test_helix31_robust.py` | **PASS** | Verified below in final check |

## 6. Known Limitations / Not Tested

- **Continuous batching on `Qwen3-1.7B` / `Qwen3-4B`:** Supported by the same code path, not concurrently benchmarked with `c=8` on the 8 GB dev laptop to avoid RAM exhaustion.
- **CPU utilization / hardware perf counters:** Not sampled directly with `perf` (tool unavailable); CPU clock state logged in JSON.
- **Model unload during heavy concurrent requests:** `handle_api_stop` cleanly joins the coordinator thread and zeroes+frees all active KV buffers; HTTP `503` drain behavior under sustained flood should be added in a future hardening pass.
- **Sanitizers (ASan/UBSan/TSan/`valgrind`):** **NOT TESTED** locally (unavailable on Fedora 43 dev host).
