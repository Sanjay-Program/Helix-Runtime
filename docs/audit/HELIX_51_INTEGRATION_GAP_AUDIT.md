# Helix Runtime 5.1 — Independent Integration Gap Audit (Phase 1)

**Audit Date:** 2026-12-29  
**Starting `HEAD`:** `fd035526e1b17b4c4c06fd353da065229241f73e` (`main`, `ahead 10` of `origin/main` @ `827fcab`)  
**Method:** Direct `grep -rl` symbol call-site inspection across `src/` and `server/` (ignoring headers and prior docs).

## 1. Real Call-Path Verification Table

| Capability / Symbol | Source Callers (Non-Header) | True Classification (Pre-5.1) |
|---|---|---|
| `helix_cb_submit` (continuous batching) | `src/platform/helix_batch_engine.c`, `server/helix_server.c` | **1. Implemented and called by production inference** |
| `helix_plan_decide_op` (cost planner) | `src/graph/exec_planner.c`, `src/gguf/qwen3.c` | **1. Implemented and called by production inference** |
| `helix_mem_reserve` (memory manager) | `src/backend/mem_manager.c`, `src/gguf/qwen3.c` | **1. Implemented and called by production inference** |
| `helix_vk_qmatmul_batch_same_x` (cmd batching) | `src/backend/vulkan/vulkan_backend.c`, `src/gguf/qwen3.c` | **1. Implemented and called by production inference** |
| `helix_bundle_open` (Safetensors + sharded index) | `src/format/model_format.c` only | **2. Implemented but only independently tested** *(Gap → Phase 2)* |
| `helix_arch_validate_bundle` | `src/arch/arch_validate.c` only | **2. Implemented but only independently tested** *(Gap → Phase 2/3)* |
| `helix_vk_rmsnorm_f32` / `helix_vk_rope_neox_f32` | `src/backend/vulkan/vulkan_backend.c` only | **2. Implemented & HW-tested, not wired into `qwen3.c`** *(Gap → Phase 4)* |
| `helix_moe_forward_one_f32` | `src/moe/moe_engine.c` only | **2. Implemented but only independently tested** *(Gap → Phase 5)* |
| `helix_mla_create` | `src/scheduler/kv_mla.c` only | **2. Implemented but only independently tested** *(Gap → Phase 6)* |
| `helix_op_graph_create` / `helix_prefix_create` | Own files only | **3. Structural planner / cache component** |
| `helix_dist_plan` | `src/dist/dist_runtime.c` only | **3. Structural topology planner** |
| `helix_rpc_worker_start` | `src/dist/dist_runtime.c` only | **4. Loopback-only single-host test** *(Gap → Phase 8)* |
| `CUDA` / `ROCm` / `SYCL` / `Metal` execution | Probe-only / absent | **5. Not implemented** |

## 2. Local Reference Check

- No local `llama.cpp` binary found in `/tmp` or repository root (`no local llama.cpp binary in /tmp or cwd`). Historical `llama.cpp` comparisons remain preserved in `benchmarks/results/`.

## 3. Helix 5.1 Integration Roadmap (Real Connections Only)

1. **Phases 2–3:** Connect `model_format.c` + `arch_registry.c` + `arch_validate.c` into **`src/model/st_runner.{h,c}`** executing real multi-layer **Llama, Mistral, AND Qwen3** forward passes + greedy generation from sharded `Safetensors` checkpoints.
2. **Phase 4:** Add intra-command-buffer `VkMemoryBarrier` **fused GPU FFN chain** (`gate+up -> barrier -> silu_mul -> barrier -> down`) directly inside `src/backend/vulkan/vulkan_backend.c` + `src/gguf/qwen3.c`, cutting submits **`113 -> 85 / token`** and eliminating `hb`/`hb2` host round-trips.
3. **Phases 5–6:** Connect `src/moe/moe_engine.c` + `src/scheduler/kv_mla.c` into **`src/model/moe_runner.{h,c}`** executing real multi-layer **Mixtral (GQA + softmax MoE)** AND **DeepSeek-V3 (MLA latent KV + sigmoid+bias+shared MoE)** autoregressive prefill + cached decode.
4. **Phase 8:** Build real **multi-process (`fork()`) layer-sharded pipeline RPC integration test** (`tests/test_dist_multiproc.c`) with failure/kill detection.
5. **Phases 9–11:** Full regression matrix (`ctest`, `test_server.py`, `test_helix31_robust.py`, `test_helix42_e2e.py`, `audit_release.py`) + [HELIX_51_VALIDATION_REPORT.md](HELIX_51_VALIDATION_REPORT.md).
