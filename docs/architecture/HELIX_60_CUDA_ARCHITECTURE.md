# Helix Runtime 6.0 — Native NVIDIA CUDA Architecture

> [!IMPORTANT]
> All CUDA code in `src/backend/cuda/` is **implemented and integrated into `backend_registry.c`**, but **NOT compiled with `nvcc` and NOT hardware-tested** on the `Intel i3-1125G4 / UHD GT2` development host (no `nvcc`, no NVIDIA GPU, no `nvidia-smi`).

## Components (`src/backend/cuda/`)
- **`cuda_backend.h` / `cuda_backend.c`:**
  - `helix_cuda_classify_sm()` — Ampere (`SM 8.0/8.6`), Ada (`SM 8.9`), Hopper (`SM 9.0`), Blackwell (`SM 10.0/12.0`). *(Pure-C, unit-tested in `test_helix60_core`.)*
  - `helix_cuda_select_gemm_path()` — architecture-aware dispatch across `warp_q4k`, `warp_q6k`, `warp_q8_0`, `cublas_f32`, `cublas_tf32`, `cublas_fp16`, `cublas_bf16`, `cublaslt_fp8` (SM89+), and `nvfp4_tc` (SM100+). *(Pure-C, unit-tested.)*
  - `helix_cuda_discover_topology()` — real `cudaDeviceCanAccessPeer()` P2P matrix and VRAM/arch discovery across up to 16 GPUs.
  - **Device Memory Pool (`64` best-fit reusable slots)** + **Pinned Host Allocator (`cudaMallocHost`/`cudaFreeHost`)** + **Non-blocking CUDA stream & event timing**.
  - **CUDA Graph Capture & Replay Cache (`32` slots)** keyed by stable batch buckets (`1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128`).
  - **Full `backend_registry.c` routing:** `helix_bk_open/close/alloc/free/upload/download/sync/gemm_f32/silu_mul_f32`.
- **`helix_cuda_kernels.cu` (`11` native kernel launchers):**
  1. `rmsnorm_f32` (warp shuffle + `rsqrtf`)
  2. `rope_neox_f32` (in-place NeoX rotary embedding)
  3. `silu_mul_f32` (fused SwiGLU)
  4. `residual_add_f32` (in-place GPU residual)
  5. `kv_store_f16` (GPU-resident FP16 KV write)
  6. `q4k_matvec` (exact GGUF `144B/256` warp-cooperative)
  7. `q6k_matvec` (exact GGUF `210B/256` warp-cooperative)
  8. `q8_0_matvec` (exact GGUF `34B/32` warp-cooperative)
  9. `gqa_attn_f32` (online-softmax causal GQA)
  10. `paged_gqa_attn_f16` (online-softmax paged FP16 KV GQA)
  11. `moe_topk_softmax_f32` (single-token MoE router)

## Validation Command on an NVIDIA CUDA Host
```bash
cmake -B /tmp/helix-cuda -DCMAKE_BUILD_TYPE=Release -DHELIX_ENABLE_CUDA=ON
cmake --build /tmp/helix-cuda -j
ctest --test-dir /tmp/helix-cuda --output-on-failure
./scripts/bench_nvidia_cuda.sh /path/to/Qwen3-0.6B-Q4_K_M.gguf
```
