# Helix Runtime 4.4 — Hybrid CPU/GPU Execution Policy

## Automatic Selection (`--backend auto`)

`helix_bk_select_auto()` chooses the fastest **verified** backend for the discovered hardware and memory budget:

1. Dedicated NVIDIA CUDA GPU (when implemented & available, not `--low-memory`).
2. Dedicated Vulkan GPU (when available, not `--low-memory`).
3. **CPU (`avx512-vnni` / `avx2` `p16` quantized engine)** when only an integrated GPU sharing system DRAM is present — **because on Tiger Lake-LP, quantized `Q4_K`/`Q6_K` CPU `p16` + continuous batching avoids F32 dequantization & shared-RAM transfer overhead.**
4. CPU fallback whenever any GPU call fails or a backend is unavailable.

## Explicit Backend Selection

```bash
helix hardware --details
helix backend list
helix run qwen3:0.6b --backend auto
helix run qwen3:0.6b --backend cpu
helix run qwen3:0.6b --backend vulkan     # warns transparently about hybrid scope
helix run qwen3:0.6b --backend cuda       # exits non-zero with clear message if absent
```

## Low-Memory Mode

```bash
helix run qwen3:0.6b --low-memory
helix config set memory_limit 2048
helix status --hardware
```

Caps `ctx_size <= 1024`, `keep_alive_sec <= 60`, sets default `memory_limit_mb = 2048`, and treats integrated GPU heaps as **shared system RAM** (never dedicated VRAM).
