# Compute Optimization & Reduction Summary (Helix 4.4)

## Real Compute Reductions Implemented Across Helix 4.0–4.4

1. **Weight-stationary `p16` INT8 dot products (`src/gguf/qwen_quant_p16.c`):** 16-row interleaved panels keep `Q4_K`/`Q6_K` weights packed for AVX-512 VNNI `VPDPBUSD`, cutting redundant unpacking and DRAM reads.
2. **True multi-sequence continuous batching (`src/gguf/qwen3.c`, `helix_batch_engine.c`):** Reads each transformer weight matrix **once per batch step** across up to `8` concurrent sequences (`2.39×` aggregate tok/s at `c=8`, `8.02×` faster P95 TTFT).
3. **Selective LM-head projection:** Only tokens with `want_logits != 0` run the `151,936`-row Qwen3 output projection.
4. **Dynamic KV-cache doubling:** Starts at `256` tokens per sequence and grows on demand, saving `87.5%` initial KV RAM at `ctx=2048`.
5. **Fused SPIR-V `silu_mul_f32` GPU kernel (`src/backend/vulkan/`):** Combines `silu(gate) * up` in one GPU shader dispatch with zero intermediate buffer materialization.
6. **Persistent model reuse (`helix-server --daemon`):** Eliminates repeated GGUF load/repack compute across requests (`544–1048 ms` saved per turn).

## Planned Next Compute Optimizations (Not Yet Implemented)

- Quantized `Q4_K` / `Q6_K` native Vulkan SPIR-V shaders (subgroup arithmetic / `VK_KHR_shader_float16_int8`).
- Persistent device-resident weight buffers + tiled shared-memory Vulkan GEMM (`16×16` / `32×32` workgroups) to move past `30.62 GFLOP/s` on Intel UHD GT2.
- Full GPU-resident KV cache & FlashAttention SPIR-V kernel for discrete GPUs.
