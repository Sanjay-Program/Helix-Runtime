# Helix Runtime 5.0 — Universal Inference Architecture

This document defines the layered execution architecture introduced incrementally starting with **Milestone A**. Existing verified Helix 4.3–4.5 code paths remain intact while new modules provide clean extension seams.

```mermaid
flowchart TD
    A["Public API Layer (C ABI, Python ctypes, OpenAI HTTP/SSE, Helix CLI/Daemon)"] --> B["Model Architecture & Format Layer (arch_registry, GGUF, Safetensors, shard index, BDM1)"]
    B --> C["Graph & Cost-Based Execution Planner (exec_planner, graph_ir, operator fusion)"]
    C --> D["Universal Quantization & Kernel Layer (quant_registry, p16 VNNI/AVX2/Scalar, SPIR-V)"]
    D --> E["Unified Memory & KV Layer (mem_manager, kv_paged, GQA/MLA adapters)"]
    E --> F["Hardware Abstraction Layer (CPU, Vulkan dlopen, future CUDA/ROCm/Intel/Metal)"]
    F --> G["Distributed Execution Layer (planned Milestones F-G: TP, PP, EP, DP, RPC)"]
```

## Layer Responsibilities & Current Status

| Layer | Repository Modules | Milestone A Status |
|---|---|---|
| **A. Public API & Serving** | `include/helix/*.h`, `server/helix_server.c`, `src/cli/` | **Implemented & verified** (`4.5.0-alpha.1`, `HELIX_ABI_VERSION=1`) |
| **B. Model Architecture & Format** | `src/arch/arch_registry.{h,c}`, `src/graph/exec_planner.{h,c}` (`format_detect`), `src/gguf/gguf.c`, `src/model/model.c` | **Registry + detector implemented & unit-tested**; full multi-arch adapters planned (Milestone C) |
| **C. Graph & Execution Planner** | `src/graph/exec_planner.{h,c}`, `src/graph/graph_ir.c` | **Cost-based planner implemented & unit-tested** (calibrated with real Helix 4.5 i3/UHD GT2 rates); full graph lowering planned (Milestones B–C) |
| **D. Quantization & Kernels** | `src/quant/quant_registry.{h,c}`, `src/gguf/qwen_quant*.c`, `src/backend/vulkan/helix_vk_shaders.h` | **Unified registry (21 formats) implemented & unit-tested**; `F32`/`Q8_0`/`Q4_K`/`Q6_K` verified on hardware |
| **E. Memory & KV Architecture** | `src/backend/mem_manager.{h,c}`, `src/scheduler/kv_paged.{h,c}` | **Unified pool manager implemented & unit-tested**; MLA latent KV cache planned (Milestone D) |
| **F. Hardware Abstraction** | `src/backend/{backend.h,backend_detect.c,backend_registry.c}`, `cpu/`, `vulkan/`, `intel/`, `cuda/`, `rocm/` | **CPU + Vulkan verified on hardware**; CUDA/ROCm probe-only (no fake execution) |
| **G. Distributed Execution** | `src/core/dist.c` (standalone helper only) | **Planned (Milestones F–G)** — multi-GPU TP/PP/EP and secure multi-node RPC not yet implemented |

## Design Invariants

1. **No Qwen3 lock-in:** Architecture metadata, tensor maps, attention/KV kinds, and MoE flags live in `helix_arch_plugin_t`.
2. **Honest capabilities:** Every architecture, quantization format, and backend records its exact verified stage; unimplemented features never silently fall back as "GPU success".
3. **Measured placement:** Operator placement compares `est_cpu_us` vs `gpu_launch_overhead_us + gpu_compute_us + xfer_us` using real profiles instead of arbitrary size thresholds.
4. **Separate memory classes:** `HELIX_MEM_POOL_DEDICATED_VRAM` and `HELIX_MEM_POOL_SHARED_IGPU` are strictly distinct.
