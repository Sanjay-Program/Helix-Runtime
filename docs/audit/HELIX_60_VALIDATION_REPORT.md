# Helix Runtime 6.0 — Final Validation Report

**Date:** 2026-12-29  
**Branch:** `main` *(local commits ONLY; **ZERO pushes to `origin`**)*  
**`origin/main`:** `827fcab475e41a86a1bf2d78f332f86665046ebc`  
**Starting `HEAD`:** `f0cd3f32c08d750ac11bbfde6bacbccaace548b6`  
**Physical Hardware Tested:** `11th Gen Intel(R) Core(TM) i3-1125G4` (4C/8T) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `7.4 GiB` RAM, `5.0 GiB` swap in use during Helix 6.0 A/B runs)  
**Licence:** MIT (`LICENSE` untouched)

## 1. Local Milestone Commits (Helix 6.0)

| Commit | Milestone | Summary |
|---|---|---|
| `c3ed02e` | A | [HELIX_60_COMPLETE_BASELINE_AUDIT.md](HELIX_60_COMPLETE_BASELINE_AUDIT.md) — source audit, execution path diagram & bottleneck map |
| `143455b` | B–E | Native CUDA 6.0 backend (`cuda_backend.{h,c}`, `helix_cuda_kernels.cu`, `backend_registry.c` wiring, stream/event/pool/pinned/Graph cache, `Q8_0`, paged `FP16` GQA, MoE router, P2P topology) — **NOT `nvcc`/HW-tested** |
| `9d4653d` | N | Restore Intel Vulkan fast decode default (**`-392` GPU ops, `-56` barriers/tok**, `HELIX_VK_FUSED_NORM=1` opt-in) + 4 raw A/B JSONs |
| `25b7ea1` | H–I/M/O/P | Energy telemetry (`RAPL`/`NVML`/`hwmon`), Execution Planner v2 (arch priors + observable explanations), ROCm HIP probe, Metal probe, `bench_helix60_matrix.sh`, `test_helix60_core` |
| *(this commit)* | S | Helix 6.0 architecture, benchmark, energy, MoE, and validation docs |

## 2. Full Regression Verification

| Suite | Result | Key Metrics |
|---|---|---|
| CMake Release build (`-j2`, `/tmp/bdna-baseline`) | **PASS** | `0` warnings in all Helix 6.0 files |
| CTest (`ctest --output-on-failure`) | **`34/34` PASS** | `14.54 s` (includes new `helix60_core`) |
| `python3 tests/test_server.py` | **`9/9` PASS** | 4-client isolation `P50=1405ms P95=1578ms`, `rss=413.2 MiB` |
| `python3 tests/test_helix31_robust.py` | **`9/9` PASS** | Batch invariance `b16` vs `b64`: `top1=785`, `max_err=0.0000` |
| `python3 tests/test_helix42_e2e.py` | **`11/11` PASS** | `openai_first_req_ms=2282.3`, `openai_reused_stream_ms=325.3`, `rss_mib=446.8` |
| `python3 scripts/audit_release.py` | **`pass=7 warn=1 fail=0`** | `572` tracked files clean, `0` secrets, `SPDX-2.3` valid, `REUSE.toml` covers `114` C/H files *(single warn = 8 uncommitted docs prior to this commit)* |

## 3. Honest Validation Tier Matrix

| Backend / Capability | Tier | Notes |
|---|---|---|
| CPU (`AVX-512 VNNI p16`, `Qwen3-0.6B/1.7B/4B`) | **Physically tested** | `339.68 PP / 42.85 TG` (`0.6B`, prior low-swap baseline) |
| Vulkan `Intel UHD GT2` (`Q4_K`/`Q6_K`/`Q8_0`, fused FFN/norm) | **Physically GPU-tested** | Fast decode default `1,800` ops vs `2,192` ops (`HELIX_VK_FUSED_NORM=1`) |
| CUDA 6.0 backend + 11 `.cu` kernels + pool + graphs + topology | **Implemented & Integrated (NOT `nvcc`/HW-tested)** | Pure-C helpers unit-tested in `test_helix60_core`; run `scripts/bench_nvidia_cuda.sh` on CUDA host |
| Energy telemetry (`src/telemetry/energy.{h,c}`) | **Unit-tested (NOT measured on host)** | RAPL `permission_denied`, NVML missing, `hwmon` absent |
| Execution Planner v2 (`src/graph/exec_planner.{h,c}`) | **Unit-tested** | Measured TGL profile + labeled analytical CUDA priors |
| Safetensors `llama`/`mistral`/`qwen3` & MoE/MLA (`Mixtral`/`DeepSeek`) | **Unit/CPU-ref-tested** | Synthetic fixture checkpoints; real multi-GB checkpoints NOT RUN |
| Multi-process RPC (`fork()` loopback) | **Unit/multi-proc tested** | Multi-node TLS/RDMA/NCCL NOT implemented |
| AMD ROCm/HIP | **Probe only (NOT HW-tested)** | Needs ROCm + AMD GPU |
| Apple Metal | **Probe only (NOT HW-tested)** | macOS/Apple Silicon only |
| `llama.cpp CUDA` / `vLLM` / `TensorRT-LLM` matched GPU benchmarks | **NOT RUN** | Requires NVIDIA GPU host |
