#!/usr/bin/env bash
# Reproducible NVIDIA CUDA validation & benchmark script for Helix Runtime 5.2.
# Run on a Linux host with NVIDIA GPU, CUDA Toolkit (nvcc), and CMake.
set -euo pipefail

MODEL="${1:-models/qwen3-0.6b/model.gguf}"
BUILD_DIR="${BUILD_DIR:-/tmp/helix-cuda-build}"

echo "=== Host GPU & CUDA Environment ==="
nvidia-smi
nvcc --version

echo "=== Configuring Helix with Native CUDA ==="
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DHELIX_ENABLE_CUDA=ON
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo "=== Running Full CTest Suite ==="
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "=== Probing CUDA Backend ==="
"${BUILD_DIR}/helix" backend list
"${BUILD_DIR}/helix" hardware --details

if [[ -f "${MODEL}" ]]; then
  echo "=== Nsight Systems Capture Command (optional) ==="
  echo "nsys profile -o helix_cuda_qwen3 ${BUILD_DIR}/helix bench ${MODEL} --ctx 512"
  echo "=== Nsight Compute Q4_K Kernel Command (optional) ==="
  echo "ncu --kernel-name regex:helix_k_q4k_matvec ${BUILD_DIR}/helix bench ${MODEL} --ctx 512"
fi
