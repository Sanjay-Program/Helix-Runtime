# Helix Runtime 6.0 — Complete Baseline & Bottleneck Audit

**Date:** 2026-12-29  
**Starting HEAD:** `f0cd3f32c08d750ac11bbfde6bacbccaace548b6` (`main`)  
**`origin/main`:** `827fcab475e41a86a1bf2d78f332f86665046ebc` (`ahead 19`, **0 pushes**)  
**Licence:** MIT (`LICENSE` untouched)

## 1. Host Environment & Resource Audit

| Resource | Measured Value |
|---|---|
| CPU | `11th Gen Intel(R) Core(TM) i3-1125G4` (4 physical cores / 8 logical threads, AVX2/FMA/F16C/AVX-512F/BW/VL/VNNI) |
| GPU | `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, `i915`, Mesa `25.3.6` ANV, Vulkan `1.4.328`, `0 MiB` dedicated VRAM, `5.54 GiB` shared RAM heap) |
| RAM | `7.4 GiB` total (`~1.2 GiB` available, `5.0 GiB` swap in use) |
| Disk | `/` `475G` total, `7.2G` free (`99%` used); `/tmp` `3.7G` tmpfs, `2.2G` free |
| Compilers | `gcc`, `g++`, `clang`, `cmake`, `ninja`, `python3`, `hipcc` (no AMD GPU) |
| Missing toolchains | `nvcc`, `nvidia-smi`, `nsys`, `ncu`, `rocm-smi`, `rocminfo`, `glslc`, `glslangValidator`, `spirv-val` |
| RAPL power | `/sys/class/powercap/intel-rapl:0/energy_uj` (`-r-------- root:root`, **`Permission denied`**) |
| Local models | `models/qwen3-0.6b/model.gguf` (`462M`), `models/qwen3-1.7b/model.gguf` (`1.2G`), `models/qwen3-4b/model.gguf` (`2.4G`) |

## 2. Actual Execution Path Diagram (Baseline `f0cd3f3`)

```mermaid
flowchart TD
    REQ["CLI / OpenAI Server / Continuous Batch"] --> Q3["src/gguf/qwen3.c::bdna_qwen3_forward()"]
    Q3 --> EMB["CPU: token_embd dequant"]
    EMB --> L["Loop 28 Layers"]
    L --> NORMQKV["Vulkan Submit #1: helix_vk_rmsnorm_qkv_chain() (1 barrier, 12 update_ds, D->H Q/K/V)"]
    NORMQKV --> QKROPE["CPU: Q/K RMSNorm + NeoX RoPE + KV Store + GQA Attention"]
    QKROPE --> OPROJ["Vulkan Submit #2: project_one_vk(attn_output) (H->D xb2, D->H xb)"]
    OPROJ --> RES1["CPU: Residual Add x += xb"]
    RES1 --> NORMFFN["Vulkan Submit #3: helix_vk_rmsnorm_ffn_chain() (3 barriers, 14 update_ds, H->D x, D->H xb)"]
    NORMFFN --> RES2["CPU: Residual Add x += xb"]
    RES2 --> L
    L --> HEAD["Vulkan Submit #85: output_weight lm_head (Q6_K) -> D->H logits"]
```

## 3. Honest Module Maturity Matrix (Baseline `f0cd3f3`)

| Subsystem | Source | Status Tier | Notes |
|---|---|---|---|
| GGUF v2/v3 + Qwen3 CPU (`AVX-512 VNNI p16`) | `src/gguf/qwen3.c`, `qwen_quant_*.c` | **Physically tested** | `339.68 PP / 42.85 TG`, `453.4 MiB` RSS (`Qwen3-0.6B-Q4_K_M`) |
| Vulkan compute (`Q4_K`/`Q6_K`/`Q8_0`, `RMSNorm`, `RoPE`, `SiLU`, fused FFN) | `src/backend/vulkan/vulkan_backend.c` | **Physically GPU-tested** | `5.1` FFN-chain TG **`8.44 tok/s`**; `5.2` norm-chain PP **`39.21 tok/s`**, TG `6.17 tok/s`, `85` submits/tok |
| Hybrid lazy upload + `exec_planner` + `mem_manager` | `src/graph/exec_planner.c`, `src/backend/mem_manager.c` | **Physically tested** | `233.72 PP / 43.32 TG`, `486.2 MiB` RSS, `cos=1.000000` |
| CUDA backend + 6 `.cu` kernels | `src/backend/cuda/cuda_backend.{h,c}`, `helix_cuda_kernels.cu` | **Implemented (NOT compile/HW-tested)** | **Gap:** `backend_registry.c` does NOT route `helix_bk_open/alloc/gemm/sync` to CUDA; no streams/events/pool/CUDA Graphs/cuBLASLt/attention/MoE/multi-GPU |
| Safetensors sharded loader + runner (`llama`/`mistral`/`qwen3`) | `src/format/model_format.c`, `src/model/st_runner.c` | **Unit/CPU-ref-tested** | Executable 2-shard fixtures (`test_st_e2e`) |
| MoE + MLA runner (`Mixtral` softmax top-2, `DeepSeek` sigmoid+bias+MLA) | `src/moe/moe_engine.c`, `src/scheduler/kv_mla.c`, `src/model/moe_runner.c` | **Unit/CPU-ref-tested** | Executable synthetic checkpoints (`test_moe_e2e`); NOT run against real multi-GB HF checkpoint |
| Continuous batching + paged KV + prefix cache | `src/scheduler/*.c`, `src/platform/helix_batch_engine.c` | **Unit/server-tested** | `9/9` `test_server.py`, `kv_prefix` not yet wired into `qwen3.c` decode loop |
| Distributed RPC & topology planner | `src/dist/dist_runtime.c` | **Unit/multi-proc tested** | Framed authenticated TCP RPC (`fork()` loopback), NOT multi-node TLS/NCCL |
| AMD ROCm/HIP backend | `src/backend/rocm/rocm_backend.c` | **Probe only** | No real HIP runtime/kernel code yet; no AMD GPU on host |
| Intel Level Zero / Apple Metal | — | **Not implemented** | Needs SDK/hardware |
| Energy/power telemetry | — | **Not implemented** | Host RAPL `energy_uj` permission-denied for non-root |

## 4. Highest-Priority Bottlenecks Found in Source Inspection

1. **Helix 5.2 Vulkan single-token decode regression (`8.44 -> 6.17 tok/s`):**
   - `helix_vk_rmsnorm_qkv_chain` and `helix_vk_rmsnorm_ffn_chain` execute `pipe_rmsnorm` with `gx = 1` workgroup on GT2 followed by a full `VkMemoryBarrier`, adding 56 extra compute barriers/token and **14 `vkUpdateDescriptorSets` calls** per layer per token even though weights never move.
   - `prefill_impl` still uses `helix_vk_ffn_swiglu_chain`, whereas `forward()` switched unconditionally to `rmsnorm_*_chain`.
2. **CPU↔GPU round-trips (`85` submits & `85` fences/token):**
   - Q/K RMSNorm, RoPE, KV cache storage, GQA attention, and residual additions execute on CPU between Vulkan submits.
3. **`backend_registry.c` missing CUDA execution wiring:**
   - `helix_bk_open(HELIX_BK_CUDA, ...)` returns `HELIX_ERR_UNSUPPORTED` even when `HELIX_HAVE_CUDA` is defined.
   - No CUDA stream/event wrapper, device memory pool, pinned host pool, CUDA Graph cache, cuBLAS/cuBLASLt GEMM dispatch, paged GPU KV cache, or grouped MoE kernel exists yet.
4. **No unified energy/telemetry collector** (`NVML`, `RAPL`, `ROCm` SMI) or **persistent auto-tuning cache**.
5. **Planner v1 is static (`helix_plan_profile_measured_host_tgl` only):**
   - Needs architecture-aware profiles for CUDA (Ampere/Ada/Hopper/Blackwell), ROCm, Metal, Vulkan, and CPU, plus runtime telemetry calibration and workload/batch/context/memory-pressure-aware decisions.
6. **AMD ROCm/HIP & Apple Metal** lack real optional backend implementations (honest compile-guarded modules with capability probing).

## 5. Measured Baseline Numbers (`f0cd3f3`, `Qwen3-0.6B-Q4_K_M`)

Source: [helix52_vk_norm_fused.json](../../benchmarks/results/helix52_vk_norm_fused.json)

| Mode | Load (ms) | PP (tok/s) | TG (tok/s) | TTFT (ms) | RSS (MiB) | Top-1 | Cos Sim | GPU Ops | Submits | Xfer (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (`AVX-512 VNNI p16`) | 707.3 | 339.68 | 42.85 | 73.6 | 453.4 | 785 | 1.000000 | 0 | 0 | 0.0 |
| Vulkan (5.2 `RMSNorm` chains) | 1331.5 | **39.21** | 6.17 | 637.6 | 834.7 | 785 | 0.997628 | 2192 | 680 | **7.3** |
| Hybrid (lazy planner → CPU) | 311.8 | 233.72 | 43.32 | 107.0 | 486.2 | 785 | 1.000000 | 0 | 0 | 0.0 |
| *(Reference)* Vulkan 5.1 (`FFN SwiGLU` only) | — | 36.37 | **8.44** | — | ~487.5 | 785 | — | — | 85/tok | 8.0 |
