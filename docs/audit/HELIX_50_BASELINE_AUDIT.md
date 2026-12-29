# Helix Runtime 5.0 — Baseline Architecture Audit (Milestone A)

**Audit Date:** 2026-12-29  
**Branch / HEAD:** `main` @ `827fcab475e41a86a1bf2d78f332f86665046ebc` *(uncommitted Helix 4.3, 4.4, 4.5, and 5.0 Milestone A work preserved)*  
**Current Package Version:** `4.5.0-alpha.1` (`HELIX_ABI_VERSION=1`, CMake `project(bdna VERSION 0.1.0)`)  
**Host Resources at Audit:** Intel Core i3-1125G4 (4C/8T), Intel UHD Graphics (TGL GT2, Mesa `25.3.6` ANV, Vulkan `1.4.328`, `5.54 GiB` shared host heap), `7.4 GiB` RAM (`1.2 GiB` available), `7.2 GiB` free on `/`, `2.3 GiB` free on `/tmp`.

## 1. Existing Repository Inventory

| Area | Key Files | Current Status |
|---|---|---|
| **Public C ABI** | `include/helix/{version,model,runtime,server}.h` | Stable `HELIX_ABI_VERSION=1`; refcounted lifecycle |
| **GGUF & Qwen3 Engine** | `src/gguf/{gguf,qwen3,qwen3_tokenizer,qwen_quant*}.c` | Production-tested CPU (`0.6B`/`1.7B`/`4B`), `p16` VNNI, dynamic F16/F32 KV, online attn, continuous batching (`bdna_qwen3_step_batch`), Vulkan/Hybrid offload (`Q4_K`/`Q6_K`/`Q8_0`) |
| **Legacy Model Engine** | `src/model/model.c` (4,713 lines) | BDM1 + Safetensors F32/BDQ8 for TinyStories & Llama-family (`SmolLM`) |
| **Graph IR** | `src/graph/graph_ir.c` (1,090 lines) | DAG/SSA IR + Kahn topo sort + liveness analysis *(not yet wired to `qwen3.c` or GPU backends)* |
| **Scheduling & KV** | `src/scheduler/{kv_paged,batch_scheduler}.c`, `src/platform/helix_batch_engine.c` | Continuous batching verified (`c=8`: `30.76 -> 73.43 tok/s`, `2.39×`); `kv_paged` used for admission while sequences hold isolated contiguous KV |
| **Backend Layer** | `src/backend/{backend.h,backend_detect.c,backend_registry.c}`, `cpu/`, `vulkan/`, `intel/`, `cuda/`, `rocm/` | CPU + real `dlopen` Vulkan SPIR-V 1.3 (`gemm_f32`, `silu_mul_f32`, `q4k/q6k/q8_0_matmul`) verified on Intel UHD GT2; `intel` aliases Vulkan ANV; `cuda`/`rocm` are probe-only |
| **Platform / CLI / API** | `src/platform/{helix_registry,helix_model_mgr,helix_client}.c`, `src/cli/`, `server/helix_server.c` | Ollama-style CLI, daemon, OpenAI-compatible HTTP/SSE server, scoped auth |
| **Standalone Research Modules** | `src/nn/moe.c`, `src/nn/ssm.c`, `src/core/dist.c`, `src/onnx/onnx_parser.c` | Standalone helpers, **not** wired into LLM serving runtime |

## 2. Key Architectural Gaps & Bottlenecks Identified

1. **Fragmented Architecture Dispatch:** `qwen3.c` hardcodes `BDNA_ARCH_QWEN3`/`BDNA_ARCH_QWEN2`, while `model.c` handles TinyStories and Llama Safetensors separately. No extensible plugin registry existed.
2. **Disconnected Quantization Tables:** `bdna_dtype_t`, `bdna_ggml_type_t`, `qwen_quant*.c`, and `helix_vk_quant_supported()` were maintained separately with no unified capability/tolerance/alignment registry.
3. **No Unified Memory Manager:** Host RAM, mmap weights, dedicated VRAM, shared integrated-GPU memory, persistent GPU buffers, and KV cache lacked one budget/admission/eviction controller.
4. **Static Hybrid Heuristic:** `qwen3.c` used a fixed `gpu_min_work = 65536` threshold rather than a measured cost model reflecting real device throughput and launch/transfer overhead.
5. **Compute-Bound Initial Vulkan Shaders:** On Intel UHD GT2 (Helix 4.5), transfer time is only **`19.0 ms` (`0.4%`)** while dispatch/compute is **`4228.3 ms` (`99.6%`)** because the initial `Q4_K`/`Q6_K` SPIR-V shaders use 1-thread-per-row byte unpacking.
6. **Duplicate Weight Residency on iGPU:** Persistent Vulkan weight buffers (`372.4 MiB`) duplicate the mmap pages (`RSS 455 -> 840 MiB` on `0.6B`). Zero-copy host-memory import is needed in Milestone B.
7. **Missing Format Abstraction:** GGUF, Safetensors, HF sharded indexes, and BDM1 lacked a shared header-only format detector/adapter layer.
8. **Missing MLA & MoE Engine Wiring:** Neither compressed latent KV cache (MLA) nor routed/shared MoE expert execution is integrated into the transformer runtime yet.

## 3. Safest Migration Strategy (Implemented in Milestone A)

Add strictly additive, zero-breakage C17 foundation modules alongside the verified Helix 4.5 engine — preserving 100% of existing APIs, tests, and uncommitted work:
- `src/arch/arch_registry.{h,c}` — extensible architecture plugin registry + GGUF detector + strict HF `config.json` parser.
- `src/quant/quant_registry.{h,c}` — unified quantization format/capability/alignment/tolerance registry with overflow-safe row sizing.
- `src/backend/mem_manager.{h,c}` — unified pool manager strictly separating dedicated VRAM from shared iGPU memory, with eviction hooks and placement planning.
- `src/graph/exec_planner.{h,c}` — cost-based operator placement planner calibrated with real Helix 4.5 host measurements + safe header-only container format detector.

See [UNIVERSAL_INFERENCE_ARCHITECTURE.md](../architecture/UNIVERSAL_INFERENCE_ARCHITECTURE.md) and [MODEL_SUPPORT_MATRIX.md](../models/MODEL_SUPPORT_MATRIX.md).
