# Initial Repository Audit — Helix Runtime

**Audit Date:** 2026-12-28  
**Branch / Commit:** `main` @ `7304449` (note: Helix 3.4 commits were fast-forwarded from `feat/helix34-multimodel` onto `main` prior to this audit; working directly on current `HEAD` without switching branches)  
**Remote:** `https://<REDACTED>@github.com/Sanjay-Program/Helix-Runtime.git` *(embedded credential detected — see Section 6)*

## 1. Project Architecture
- **Core Runtime:** Native C17 library (`libbdna.a`, `libbdna.so`) + CLI (`helix`).
- **Source Size:** `56` tracked C/H files under `src/` and `include/`.
- **Build System:** CMake 3.16+ (`project(bdna VERSION 0.1.0 LANGUAGES C)`), C17 required, target-isolated AVX2/FMA (`src/simd/simd_avx2.c`, `src/simd/generated_kernels.c`, `src/gguf/qwen_quant_avx2.c`) and AVX-512F/BW/VL/VNNI (`src/gguf/qwen_quant_vnni.c`, `src/gguf/qwen_quant_p16.c`) translation units gated by runtime CPUID+XCR0 checks.

## 2. Feature Verification Status

| Feature | Status | Evidence |
|---|---|---|
| C17 native build & library | Verified | `/tmp/bdna-baseline`, `17/17` CTests |
| GGUF v2/v3 parser & `helix --model-info` | Verified | `tests/test_gguf.c`, verified on `0.6B`/`1.7B`/`4B` |
| `Q4_K` / `Q6_K` / `Q5_K` / `Q8_K` codecs + AVX2/VNNI | Verified | `tests/test_qwen_quant.c` |
| `p16` repacking (streamed + tied-embedding guard) | Verified | `0.6B` (untied), `1.7B` (untied), `4B` (tied) |
| Dynamic KV-cache doubling (`256→ctx_max`) | Verified | `498+4` in `ctx=512`, `600` in `ctx=2048` |
| Online attention (`TILE=64`, `F16`/`F32` KV) | Verified | `cos = 1.00000000` (`avx2-f32`, `f32` KV) |
| Adaptive n-gram speculative decoding | Verified | `6/6` workloads exact greedy match (`4T`) |
| `Qwen3-0.6B`, `1.7B`, `4B` (`Q4_K_M`) | Verified | Raw JSONs in `benchmarks/results/` |
| `Qwen3-8B` | Not verified | Skipped (insufficient RAM/disk on host) |
| `qwen2` (`Qwen2.5`) | Partial | Metadata parsed; QKV `.bias` rejected explicitly |
| GPU / CUDA / Metal backends | Not implemented | Stub CMake options / enum values only |
| Production HTTP serving / continuous batching | Not implemented | CLI/library only |

## 3. Third-Party Dependencies
- **Linked runtime dependency:** `libpcre2-8` (`10.47` installed on Fedora 43, `BSD-3-Clause`).
- **System libraries:** POSIX Threads (`Threads::Threads`), `libm`, optional `OpenMP` (`OFF` by default).
- **Bundled third-party C directories:** None detected (`vendor/`, `third_party/` absent).
- **External test/reference-only:** `llama.cpp` (`009a11332`, build `8737`, MIT — never linked into Helix), Python 3 (`PSF-2.0`), optional PyTorch/Transformers/safetensors.

## 4. Existing Licences & Copyright Ownership Uncertainties
- **`LICENSE`:** MIT License, `Copyright (c) 2026 BehaviorDNA` (preserved untouched).
- **Ownership uncertainty (IP acquisition gap):** `LICENSE` names `BehaviorDNA`, while `AUTHORS.md`, `CITATION.cff`, and `git log --format='%an <%ae>' | sort -u` show a single author: `Sanjay-Program <sanjaymurugadosscsbs02@gmail.com>` (`Sanjay Murugadoss`). Legal relationship between `BehaviorDNA` and Sanjay Murugadoss must be documented (e.g., entity formation, dba, or copyright confirmation) prior to any acquisition.
- **Missing SPDX headers:** `0 / 56` files under `include/` and `src/` currently contain `SPDX-License-Identifier` headers (to be addressed cleanly via `REUSE.toml` and legal docs without unnecessarily modifying inference kernels).
- **Missing legal files:** `NOTICE`, `COPYRIGHT`, `THIRD_PARTY_NOTICES.md`, `THIRD_PARTY_LICENSES/`, `docs/legal/*`, `SBOM.spdx.json`.
- **No CLA/DCO enforced yet:** Future external contributors would require explicit DCO/CLA policy before proprietary dual-licensing or assignment.

## 5. Tracked Artifact & Hygiene Check
- **Tracked binaries/models/large files:** None (`git ls-files` clean; `models/` is gitignored).
- **Untracked local artifacts present on disk (not committed):** `models/` (`0.6B`/`1.7B`/`4B` GGUFs), `build/`, `venv/`, `venv_bench/`, stale root `libbdna.a`/`libbdna.so`/`test_*`.

## 6. Security Concerns
- **Embedded credential in local `.git/config`:** `origin` URL embeds a GitHub credential (redacted as `<REDACTED>`). **Action required:** revoke/rotate the token on GitHub and migrate to SSH or `gh auth setup-git`.
- **Tracked source secret scan:** `0` matches for common token/key regexes (`ghp_`, `github_pat_`, `AKIA`, `sk-`, private key headers).
- **Sanitizers/fuzzing gap:** `libasan`, `libubsan`, `libtsan`, `valgrind`, `perf`, `clang-tidy`, `cppcheck` are not installed in this dev environment. No sustained fuzzing campaign has been performed on the GGUF/Safetensors parsers.

## 7. Benchmark Evidence & Documentation Gaps
- **Raw JSONs present and verified:** `benchmarks/results/helix34_results.json`, `qwen3_1_7b_helix34.json`, `qwen3_4b_helix34.json`, `logit_parity_100_helix32.json`, `parity_investigation_helix33.json`, `spec_adaptive_helix33.json`, `concurrency_longctx_helix33.json`.
- **Major gap:** `README.md` is outdated — it still describes BDNA v0.1 (`GGUF: Not supported`, `15` tests, `TinyStories`/`SmolLM-135M` only) and omits all verified Helix 3.0–3.4 capabilities and benchmarks.
- **Acquisition readiness verdict:** **NOT YET LEGALLY ACQUISITION-READY.** Technical proof is strong on CPU `Qwen3-0.6B/1.7B/4B`, but entity/copyright clarification (`BehaviorDNA` vs Sanjay Murugadoss), CLA/DCO adoption, clean-room provenance attestation for GGML-compatible block layouts, and fuzzing/sanitizer runs remain open before whole-project acquisition.
