# Helix Runtime 5.2 — NVIDIA CUDA Benchmark Plan & Status

**Status:** **NOT RUN — NO NVIDIA GPU OR `nvcc` TOOLCHAIN ON DEVELOPMENT HOST**

Never fabricate NVIDIA tokens/sec, latency, VRAM, or energy numbers. This document provides the **exact reproducible validation command** to execute on a CUDA-equipped host (Ampere, Ada, Hopper, or Blackwell).

## Reproducible Command

```bash
chmod +x scripts/bench_nvidia_cuda.sh
./scripts/bench_nvidia_cuda.sh models/qwen3-0.6b/model.gguf
```

## Optional Nsight Profiling Commands

```bash
# End-to-end launch & CUDA Graph overhead timeline
nsys profile -o helix_cuda_qwen3 /tmp/helix-cuda-build/helix bench models/qwen3-0.6b/model.gguf --ctx 512

# Kernel-level memory bandwidth & occupancy for Q4_K
ncu --kernel-name regex:helix_k_q4k_matvec /tmp/helix-cuda-build/helix bench models/qwen3-0.6b/model.gguf --ctx 512
```

## Matched Baseline Protocol (Required Before Any Claim)

Compare Helix CUDA against `llama.cpp` CUDA, `vLLM`, and `TensorRT-LLM` using identical GPU, driver, CUDA version, model checkpoint, quantization (`Q4_K_M` where supported), context length, prompt/output tokens, batch size, and sampling settings. Record measured `nvidia-smi --query-gpu=power.draw` power samples (never TDP limits) for Joules/token and tokens/watt.
