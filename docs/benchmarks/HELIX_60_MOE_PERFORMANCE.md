# Helix Runtime 6.0 — MoE & MLA Performance

## 1. Implemented MoE Subsystems
| Component | Source | Validation Tier |
|---|---|---|
| Mixtral softmax top-k routing + SwiGLU experts | `src/moe/moe_engine.c`, `src/model/moe_runner.c` | **Unit/CPU-ref-tested** (`test_moe_engine`, `test_moe_e2e`) |
| DeepSeek sigmoid+bias+shared expert + MLA compressed KV | `src/moe/moe_engine.c`, `src/scheduler/kv_mla.c`, `src/model/moe_runner.c` | **Unit/CPU-ref-tested** (`test_kv_advanced`, `test_moe_e2e`, `71.1×` theoretical MLA compression) |
| Expert residency placement planner | `helix_moe_plan_placement()` | **Unit-tested** |
| CUDA top-k softmax router kernel | `helix_cu_moe_topk_softmax_f32` (`helix_cuda_kernels.cu`) | **Implemented (NOT `nvcc`/HW-tested)** |

## 2. Real Checkpoint Benchmarks (`Mixtral-8x7B`, `DeepSeek-V2/V3`)
- **Status: NOT RUN.** Available host RAM (`7.4 GiB`) and disk (`7.2 GiB` free) cannot hold multi-ten-GB real MoE checkpoints.
- No `2×` MoE speedup is claimed until executed on real checkpoints and matched hardware.
