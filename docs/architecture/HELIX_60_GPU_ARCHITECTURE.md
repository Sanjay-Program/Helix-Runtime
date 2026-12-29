# Helix Runtime 6.0 — Universal GPU Architecture

**Status:** C17 backend ABI & registry active; Vulkan physically GPU-tested on `Intel UHD GT2`; CUDA 6.0 implemented (NOT `nvcc`/HW-tested); ROCm/Metal probe-only.

## Layered Execution Architecture

```mermaid
flowchart TD
    APP["CLI / OpenAI Server / Continuous Batching"] --> PLAN["Execution Planner v2 (src/graph/exec_planner.c)"]
    PLAN --> REG["Backend Registry (src/backend/backend_registry.c)"]
    REG --> CPU["CPU (scalar / AVX2 / AVX-512 VNNI p16) — PHYSICALLY TESTED"]
    REG --> VK["Vulkan 1.4 ANV (Q4_K/Q6_K/Q8_0, fused FFN/norm) — PHYSICALLY GPU-TESTED"]
    REG --> CU["CUDA 6.0 (streams, pool, graphs, cuBLAS, paged GQA, MoE) — NOT nvcc/HW-TESTED"]
    REG --> ROCM["ROCm/HIP (hipGetDeviceCount probe) — PROBE ONLY"]
    REG --> MTL["Apple Metal (macOS probe) — PROBE ONLY"]
    PLAN --> MEM["Memory Manager (src/backend/mem_manager.c)"]
    PLAN --> EN["Energy Telemetry (src/telemetry/energy.c)"]
```

## Hardware-Adaptive Selection Rules
- **Dedicated NVIDIA CUDA (`HELIX_DEV_DGPU`):** selected only when `cudaGetDeviceCount() > 0` and model+KV fit inside free VRAM.
- **Integrated GPU (`Intel UHD GT2`):** `exec_planner.c` compares measured CPU `AVX-512 VNNI p16` vs Vulkan `Q4_K` GOPS and honestly selects CPU by default (`--backend vulkan` forces GPU).
- **ROCm / Metal:** honestly report `available = 0` on non-AMD / non-Apple hosts and never fake execution.
- **Zero silent CPU fallback inside GPU benchmarks:** `helix_vk_ctx_device_lost` and `cpu_fallback_ops` are tracked explicitly.
