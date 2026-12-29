# Helix Runtime — Complete Platform Baseline Audit

**Audit Date:** 2026-12-29  
**Branch:** `main` (`ahead 2` of `origin/main` @ `827fcab`)  
**Starting `HEAD`:** `fab0b033c0b824a04cfcc4afbdf5f20bb4768104`  
**Working Tree:** Clean  
**Remote Push Policy:** **Local commits ONLY. NEVER push.**

## 1. Host Environment & Resource Limits

| Resource | Measured Value | Constraint |
|---|---|---|
| **CPU** | `11th Gen Intel(R) Core(TM) i3-1125G4 @ 2.00GHz` | 4 cores / 8 threads (`AVX2`, `FMA`, `F16C`, `AVX-512F/BW/VL/VNNI`) |
| **GPU** | `Intel(R) UHD Graphics (TGL GT2)` (`8086:9a78`, `i915`, Mesa `25.3.6` ANV, Vulkan `1.4.328`) | `5.54 GiB` **shared system RAM heap**, `0 MiB` dedicated VRAM |
| **RAM** | `7.4 GiB` total (`1.3 GiB` available) | Swap: `7.4 GiB` (`4.9 GiB` used) |
| **Disk** | `7.2 GiB` free on `/` (`99%` used), `2.3 GiB` free on `/tmp` | No large downloads / no heavyweight SDKs |
| **Local Models** | `models/qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b` | Untracked; reuse `0.6B` only for small local checks |
| **Vulkan Extensions** | `VK_EXT_external_memory_host`, `VK_EXT_memory_budget`, `VK_KHR_push_descriptor`, `VK_KHR_timeline_semaphore`, `VK_KHR_shader_float16_int8` | No `VK_KHR_subgroup`, no `VK_KHR_cooperative_matrix` |
| **Unavailable Hardware/SDKs** | NVIDIA CUDA, AMD ROCm, Intel Level Zero, Apple Metal, multi-GPU, multi-node, ASan/UBSan/TSan/`valgrind` | Cannot hardware-validate |

## 2. Already Implemented Capabilities (Do NOT Duplicate)

- **Public C ABI & Runtime:** `include/helix/{version,model,runtime,server}.h` (`HELIX_ABI_VERSION=1`, `4.5.0-alpha.1`)
- **CPU Engine:** `src/gguf/qwen_quant{,_avx2,_vnni,_p16}.c`, `src/simd/` (runtime CPUID+XCR0 guarded AVX-512 VNNI/AVX2/scalar)
- **Qwen3 GGUF Engine:** `src/gguf/{gguf,qwen3,qwen3_tokenizer}.c` (`0.6B`/`1.7B`/`4B`, F16/F32 dynamic KV, online attn, continuous batching)
- **Vulkan GPU Engine:** `src/backend/vulkan/{gen_spirv.py,helix_vk_shaders.h,vulkan_backend.c}` (cooperative 32-thread `Q4_K`/`Q6_K`, `Q8_0`, `gemm_f32`, `silu_mul_f32`, `VkPipelineCache`, cmd-buffer batching `197->113` submits/tok, device-lost guard)
- **Registries & Managers:** `src/arch/arch_registry.{h,c}`, `src/quant/quant_registry.{h,c}`, `src/backend/mem_manager.{h,c}`, `src/graph/exec_planner.{h,c}`
- **Serving / Daemon / CLI:** `server/helix_server.c`, `src/platform/{helix_registry,helix_model_mgr,helix_client,helix_batch_engine}.{h,c}`, `src/cli/`
- **Verified Baseline Suites:** `25/25` CTests, `9/9` `test_server.py`, `9/9` `test_helix31_robust.py`, `11/11` `test_helix42_e2e.py`, `audit_release.py` (`pass=7 warn=1 fail=0`).

## 3. Prioritized Gap Analysis

| Priority | Gap | Target Milestone |
|---|---|---|
| **P0** | No strict Safetensors JSON + sharded index (`*.index.json`) loader unified with GGUF tensor view | **Milestone C** (`src/format/model_format.{h,c}`) |
| **P0** | `BDNA_GPU_HYBRID` eagerly uploads `372.4 MiB` even when `exec_planner` routes `100%` of ops to CPU | **Milestone D/E** (`src/gguf/qwen3.c`) |
| **P1** | No architecture tensor-map validator or standalone fusion/lifetime execution graph builder | **Milestone D/E** (`src/arch/arch_validate.{h,c}`, `src/graph/op_graph.{h,c}`) |
| **P1** | Missing GPU `RMSNorm` and `RoPE` SPIR-V 1.3 compute shaders | **Milestone H** (`src/backend/vulkan/gen_spirv.py`) |
| **P1** | Missing prefix-caching KV pool & MLA compressed latent KV adapter | **Milestone J** (`src/scheduler/kv_{prefix,mla}.{h,c}`) |
| **P1** | Missing integrated MoE top-k router + shared/routed DeepSeekMoE execution engine | **Milestone K** (`src/moe/moe_engine.{h,c}`) |
| **P2** | Missing multi-GPU topology/parallelism planner & authenticated TCP worker RPC transport | **Milestones L–M** (`src/dist/dist_runtime.{h,c}`) |
| **P2** | Missing Python / Node.js / cURL SDK examples & consolidated final platform report | **Milestones P & V** (`examples/sdk/`, `docs/audit/`) |
| **External Blocker** | CUDA, ROCm, Level Zero, Metal, real multi-GPU, multi-node cluster, sanitizers | Document honestly as unvalidated |
