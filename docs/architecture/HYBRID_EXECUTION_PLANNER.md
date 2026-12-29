# Helix Runtime 5.0 — Hybrid Execution Planner Integration (Milestone B.2)

**Files:** `src/graph/exec_planner.{h,c}`, `src/gguf/qwen3.c`

## What Changed

Previously `src/gguf/qwen3.c` used a hardcoded `work >= m->gpu_min_work` (`65536`) rule in `BDNA_GPU_HYBRID`, blindly dispatching `56` large ops to Intel UHD GT2 even though CPU `avx512-vnni p16` was faster (`38.16 tok/s` prefill vs `147–236 tok/s` CPU!).

In Milestone B.2, `planner_allows_gpu()` inside `src/gguf/qwen3.c` calls **`helix_plan_decide_op(&m->cost_prof, &node, &dec)`** for every projection in `BDNA_GPU_HYBRID`, comparing:
- `est_cpu_us` (from calibrated CPU `Q4_K`/`Q6_K` throughput)
- `est_gpu_us = launch_overhead_us + compute_us + xfer_us` (from calibrated Vulkan GT2 throughput + measured `390 us` sync submit/fence latency)
- Backend quantization support (`helix_quant_supported_on`)
- Live device-lost state (`helix_vk_ctx_device_lost`)

## Verified Result on `Intel Core i3-1125G4 + UHD GT2`

| Mode | Pre-B.2 (`work >= 65536`) | Post-B.2 (`exec_planner`) |
|---|---:|---:|
| **`hybrid` prefill (`pp`)** | `38.16 tok/s` | **`186.26 tok/s` (`4.88×` faster!)** |
| **`hybrid` cosine vs CPU** | `0.998195` | **`1.000000`** |
| **Planner decisions** | *(hardcoded threshold)* | `gpu=0, cpu=1576` (honest!) |

Explicit modes remain preserved:
- `BDNA_GPU_OFF`: pure CPU (zero GPU initialization or uploads).
- `BDNA_GPU_VULKAN`: forces Vulkan GPU for all supported quantized projections (with safe CPU fallback on `VK_ERROR_DEVICE_LOST` or error).
- `BDNA_GPU_HYBRID`: cost-based planner selects CPU or GPU per operation using measured profiles.

*(Follow-up optimization: lazy-upload weights to GPU only when `exec_planner` selects at least one GPU op for the model, saving `372.4 MiB` RSS on iGPU hosts where all ops route to CPU.)*
