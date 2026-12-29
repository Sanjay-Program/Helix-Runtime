# Helix Runtime 4.0 — M0 Baseline Report

**Date:** 2026-12-29  
**Active Branch / Commit:** `main` @ `30ddab8` (synced with `origin/main`; no branch switched, no commit/push/merge performed)  
**Note on Branch Rule:** Prior Helix 3.4 work (`feat/helix34-multimodel` @ `bf215cc`) had already been fast-forwarded to `main` @ `30ddab8`. Per Section 2 (*"If the repository has changed, inspect the actual branch and preserve its current state"*), M0 inspected `main` in place without switching branches.

## 1. Git Remote & Secret Hygiene
- `origin`: `https://github.com/Sanjay-Program/Helix-Runtime.git` — **no embedded credential present** (previously reported PAT has been removed from remote URL; confirm on GitHub that any old token is revoked/rotated).
- `scripts/audit_release.py`: `0` secret regex hits across `404` tracked files; `0` tracked models or binaries.

## 2. Host Hardware, Compiler & Resource Inventory
| Item | Measured Value |
|---|---|
| OS / Kernel | Fedora Linux 43, kernel `7.3.6-100.fc43.x86_64` |
| CPU | Intel Core i3-1125G4 (Tiger Lake-LP, 4C / 8T, `2.00 GHz` base) |
| Caches | L1d `192 KiB` (4×), L2 `5 MiB` (4×), L3 `8 MiB` (1×) |
| Compiler / Build | GCC `15.3.1`, CMake `3.31.11`, Python `3.14.10` |
| RAM | `7.4 GiB` total, **`2.7–3.0 GiB` available**, `7.4 GiB` swap (`49 MiB` used) |
| Disk `/` | `475 GiB` total, **`5.9 GiB` free (99% used)** |
| Disk `/tmp` | `3.7 GiB` `tmpfs` (`6.6 MiB` used before build) |
| Build Dir Reused | `/tmp/bdna-baseline` (conserves root SSD; rebuilt cleanly in `1m15s`) |
| Unavailable Tools | `valgrind`, `perf`, `clang-tidy`, `cppcheck`, `libasan`, `libubsan`, `libtsan`, `syft`, `spdx-tools` |

## 3. Freshly Reproduced Baseline Test Results (`main` @ `30ddab8`)

| Suite | Command | Result | Notes |
|---|---|---|---|
| Release Build | `cmake -S . -B /tmp/bdna-baseline -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/bdna-baseline -j2` | **PASS** | `libbdna.a` (`1.1M`), `libbdna.so` (`823K`), `helix` (`273K`) |
| Core CTests | `ctest --test-dir /tmp/bdna-baseline --output-on-failure --parallel 1` | **PASS (`17/17`)** | `2.51 s` total |
| Robustness Suite | `python3 tests/test_helix31_robust.py` | **PASS (`9/9`)** | Overflow, mem-limit, bad kernel/magic/corrupt GGUF, 3× reload, `--no-repack`, `498+4` in `ctx=512`, `b16==b64` |
| Irregular Concurrency | `test_helix33_concurrency.test_irregular_concurrency()` | **PASS (`48/48`)** | `L=1..65` across `1T/2T/3T/4T`, `worst_diff = 0.0` |
| Model Info (`0.6B`) | `/tmp/bdna-baseline/helix --model-info models/qwen3-0.6b/model.gguf` | **PASS** | `0` unsupported, `ctx=2048 est_max=688.9 MiB [SAFE]` |
| Model Info (`1.7B`) | `/tmp/bdna-baseline/helix --model-info models/qwen3-1.7b/model.gguf` | **PASS** | `0` unsupported, `ctx=2048 est_max=1451.3 MiB [SAFE]` |
| Model Info (`4B`) | `/tmp/bdna-baseline/helix --model-info models/qwen3-4b/model.gguf` | **PASS** | `0` unsupported, `tied=1`, `ctx=2048 est_max=2676.1 MiB [TIGHT]` |
| IP / Docs / SBOM Audit | `python3 scripts/audit_release.py` | **PASS (`8/8`)** | `pass=8, warn=0, fail=0` (prior to adding new M0 docs) |
| Partial-tile & Long-ctx (`ctx=4096`) | `tests/test_helix33_concurrency.py` | **NOT RUN** (in this M0 pass) | Previously verified (`5/5` long-ctx, `avx2-f32 cos=1.00000000`) |
| Fresh `llama-bench` rerun | `benchmarks/run_helix34_bench.py` | **NOT RUN** (in this M0 pass) | Historical JSONs preserved in `benchmarks/results/` |

## 4. Existing Models on Disk (Untouched, Gitignored)
- `models/qwen3-0.6b/model.gguf` (`462 MiB`)
- `models/qwen3-1.7b/model.gguf` (`1.2 GiB`)
- `models/qwen3-4b/model.gguf` (`2.4 GiB`)

## 5. Preserved Historical Evidence (Not Claimed as New Helix 4.0 Results)
`benchmarks/results/` contains 14 preserved JSON artifacts including `helix34_results.json`, `qwen3_1_7b_helix34.json`, `qwen3_4b_helix34.json`, `logit_parity_100_helix32.json`, `parity_investigation_helix33.json`, `concurrency_longctx_helix33.json`, and `spec_adaptive_helix33.json`.

## 6. Licensing & Dependency Summary
- Existing license preserved verbatim: `MIT License`, `Copyright (c) 2026 BehaviorDNA` (`LICENSE`).
- Detailed inventories already maintained in [docs/legal/LICENSING.md](../legal/LICENSING.md), [docs/legal/DEPENDENCY_INVENTORY.md](../legal/DEPENDENCY_INVENTORY.md), [docs/legal/IP_OWNERSHIP.md](../legal/IP_OWNERSHIP.md), and [docs/legal/SBOM.spdx.json](../legal/SBOM.spdx.json).
- Open ownership item: written confirmation of `BehaviorDNA` ↔ Sanjay Murugadoss copyright relationship remains **OPEN**.

## 7. M0 Acceptance Verdict
**PASS.** All baseline builds, unit/regression tests (`17/17`), robustness tests (`9/9`), irregular concurrency checks (`48/48`), model inspections (`0.6B`/`1.7B`/`4B`), and audit checks (`8/8`) succeeded cleanly. Ready to begin **M1** upon user approval.
