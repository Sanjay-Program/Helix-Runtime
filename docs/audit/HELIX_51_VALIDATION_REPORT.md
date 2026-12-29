# Helix Runtime 5.1 — Validation Report (Phases 1–11)

**Date:** 2026-12-29  
**Branch:** `main` *(local commits ONLY; **ZERO pushes to `origin`**)*  
**`origin/main` Base:** `827fcab475e41a86a1bf2d78f332f86665046ebc`  
**Hardware Tested:** `11th Gen Intel(R) Core(TM) i3-1125G4` (4C/8T) + `Intel(R) UHD Graphics (TGL GT2)` (Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host heap, `7.4 GiB` RAM, Fedora Linux 43)  
**Licence:** MIT (`LICENSE` untouched)

## 1. Local Milestone Commits (Helix 5.1)

| Commit | Phase | Summary |
|---|---|---|
| `8142d9d` | Phase 1 | [HELIX_51_INTEGRATION_GAP_AUDIT.md](HELIX_51_INTEGRATION_GAP_AUDIT.md) — direct call-path grep audit |
| `f134289` | Phases 2–3 | `src/model/st_runner.{h,c}` + `tests/test_st_e2e.c` — executable 2-shard Safetensors runner (`llama`, `mistral`, `qwen3`) |
| `76f804f` | Phase 4 | Fused intra-command-buffer GPU SwiGLU FFN chain (`gate+up -> VkMemoryBarrier -> silu_mul -> VkMemoryBarrier -> down`) — **`85` submits/tok, `8.44 tok/s` (`3.56×` vs Helix 4.5)** |
| `1f2783b` | Phases 5–6 | `src/model/moe_runner.{h,c}` + `tests/test_moe_e2e.c` — executable Mixtral-GQA MoE & DeepSeek-MLA+MoE transformer runner |
| `7ce72fe` | Phase 8 | `tests/test_dist_multiproc.c` — 2-process `fork()` pipeline RPC + cross-worker auth rejection + `SIGKILL` detection |
| *(this commit)* | Phase 11 | `HELIX_51_VALIDATION_REPORT.md` |

## 2. Vulkan GPU Progression (`Qwen3-0.6B-Q4_K_M`, `Intel UHD GT2`, Exact `"The capital of France is Paris."`)

| Stage | Submits / tok | Total Submits | Vulkan `disp` | Vulkan `xfer` | Vulkan PP | **Vulkan TG** | Speedup vs 4.5 TG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Helix 4.5 (1-thr/row) | `197` | `1,576` | `4228.3 ms` | `19.0 ms` | `18.51 tok/s` | `2.37 tok/s` | `1.00×` |
| 5.0-MB (32-thr coalesced) | `197` | `1,576` | `3732.2 ms` | `42.9 ms` | `19.01 tok/s` | `2.69 tok/s` | `1.14×` |
| 5.0-MB.2 (`QKV`/`GU` batch) | `113` | `904` | `2335.7 ms` | `46.8 ms` | `29.89 tok/s` | `4.38 tok/s` | `1.85×` |
| **5.1 Phase 4 (Fused GPU FFN chain)** | **`85`** | **`680`** | **`1459.8 ms`** | **`8.0 ms`** | **`36.37 tok/s`** | **`8.44 tok/s`** | **`3.56×`** |

Direct hardware kernel parity on `Intel UHD GT2`:
- `Q4_K` (`128×512×2`): `cos=1.0000000`, `max_err=3.624e-05`
- `Q6_K` (`128×512×2`): `cos=1.0000000`, `max_err=7.629e-05`
- `Q8_0` (`128×512×2`): `cos=1.0000000`, `max_err=1.907e-06`
- `RMSNorm` (`4×1024`): `cos=1.0000000`, `max_err=2.384e-07`
- `RoPE NeoX` (`16×128`): `cos=1.0000000`, `max_err=1.192e-07`
- **Fused `FFN SwiGLU` (`256→512→256 × 2`):** `cos=1.0000000`, `rel_err=1.627e-07`

Hybrid lazy-upload on `i3-1125G4 + UHD GT2`: `load=275 ms`, `pp=379.76 tok/s`, `tg=44.63 tok/s`, `rss=487.5 MiB`, `cos=1.000000` (vs CPU `146.38 PP / 40.23 TG`, `453.2 MiB` under same run).

## 3. Strict Four-Tier Capability Status

### IMPLEMENTED AND END-TO-END TESTED
- **Qwen3 GGUF CPU & continuous batching:** `33/33` CTests, `9/9` server (`4`-client `P50=695ms`, `P95=808ms`, `kv_used=0`), `9/9` robust, `11/11` E2E (`openai_reused_stream_ms=293.5`, `rss=423.7 MiB`)
- **Qwen3 GGUF Vulkan GPU (fused FFN chain + QKV batch):** `85` submits/tok, `8.44 tok/s` TG, `36.37 tok/s` PP, `cos=0.997628`, exact greedy text
- **Qwen3 Hybrid (`exec_planner` + `mem_manager` + lazy upload):** `487.5 MiB` RSS, `cos=1.000000`
- **Sharded Safetensors runner (`st_runner`):** `llama` (F32, untied), `mistral` (BF16, untied), `qwen3` (F32, tied + Q/K RMSNorm) — 2-shard synthetic checkpoints end-to-end greedy generation + repeatability verified (`st_e2e`)
- **MoE + DeepSeek-MLA transformer runner (`moe_runner`):** Mixtral-GQA (`kv=4096 B`) and DeepSeek-MLA (`kv=1280 B`, `3.2×` smaller even at 4 heads!) wired directly to `moe_engine.c` + `kv_mla.c` (`moe_e2e`)
- **Multi-process authenticated pipeline RPC:** 2 separate OS processes (`fork()`), cross-worker auth rejection, exact `<1e-6` pipeline parity, `SIGKILL` failure detection (`dist_multiproc`)

### IMPLEMENTED BUT NOT END-TO-END TESTED
- `kv_prefix.c` (tenant-scoped prefix cache unit-tested, not wired into `helix_batch_engine.c`)
- `op_graph.c` (fusion + liveness planner unit-tested, not wired into `qwen3.c`)
- `helix_vk_rmsnorm_f32` / `helix_vk_rope_neox_f32` (verified on Intel UHD GT2 directly, not yet wired into full-layer Vulkan chain)
- `st_runner` / `moe_runner` with **real pretrained external Hugging Face checkpoints** (tested on synthetic fixtures due to disk/RAM limits)

### HARDWARE-UNVALIDATED
- Physical multi-GPU `TP/PP/EP/DP` execution (no multi-GPU machine)
- Multi-machine cluster RPC across independent hosts (`dist_multiproc` is single-host multi-process)
- Physical `VK_ERROR_DEVICE_LOST` hardware reset (verified via fault injection)
- Fresh same-session `llama.cpp` comparison (no local `llama.cpp` binary present on host; historical JSONs preserved)

### NOT IMPLEMENTED
- Native `CUDA`, `HIP/ROCm`, `Intel SYCL/Level Zero`, and `Apple Metal` execution engines
- Full GPU-resident attention + KV cache to collapse submits `85 -> 1 / tok`
- Whole-mmap `VK_EXT_external_memory_host` zero-copy import
- TLS-encrypted remote RPC, RDMA/InfiniBand, NCCL/RCCL collectives
- Multimodal vision/audio/video encoders
- `GPTQ`/`AWQ`/`EXL2`/`NVFP4`/`MXFP*` runtime kernels

## 4. Final Verification Suite

| Suite | Result |
|---|---|
| CMake Release build (`-j2`) | **PASS** |
| CTest (`33/33`, `12.18 s`) | **PASS** |
| `tests/test_server.py` (`9/9`) | **PASS** (`P50=695ms`, `P95=808ms`, `rss=423.1 MiB`, `kv_used=0`) |
| `tests/test_helix31_robust.py` (`9/9`) | **PASS** (`max_err=0.0000`) |
| `tests/test_helix42_e2e.py` (`11/11`) | **PASS** (`openai_reused_stream_ms=293.5`, `rss=423.7 MiB`) |
| `scripts/audit_release.py` | **`pass=8 warn=0 fail=0`** (`552` tracked files, `0` secrets, `110` C/H covered) |
