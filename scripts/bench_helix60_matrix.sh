#!/usr/bin/env bash
# Helix Runtime 6.0 — Reproducible Multi-Backend & llama.cpp Matched Benchmark Harness
# Usage:
#   ./scripts/bench_helix60_matrix.sh /path/to/model.gguf [out_dir]
# Optional env:
#   LLAMA_BENCH=/path/to/llama-bench
#   HELIX_BUILD=/tmp/helix-cuda-build
set -euo pipefail

MODEL="${1:?Usage: $0 /path/to/model.gguf [out_dir]}"
OUT_DIR="${2:-benchmarks/results/helix60/host_$(date +%Y%m%d_%H%M%S)}"
BUILD_DIR="${HELIX_BUILD:-/tmp/bdna-baseline}"
mkdir -p "${OUT_DIR}"

echo "=== Helix 6.0 Benchmark Matrix ===" | tee "${OUT_DIR}/summary.txt"
echo "Model: ${MODEL}" | tee -a "${OUT_DIR}/summary.txt"
echo "Host:  $(uname -a)" | tee -a "${OUT_DIR}/summary.txt"
sha256sum "${MODEL}" | tee -a "${OUT_DIR}/summary.txt"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,power.limit --format=csv \
        | tee "${OUT_DIR}/nvidia_gpu.csv"
else
    echo "NVIDIA GPU: NOT PRESENT (skipping CUDA runs)" | tee -a "${OUT_DIR}/summary.txt"
fi

if [[ -x "${BUILD_DIR}/test_vulkan_qwen3" ]]; then
    "${BUILD_DIR}/test_vulkan_qwen3" "${MODEL}" "${OUT_DIR}/vulkan_fast_decode.json" \
        | tee "${OUT_DIR}/vulkan_fast_decode.log"
fi

if command -v "${LLAMA_BENCH:-llama-bench}" >/dev/null 2>&1; then
    "${LLAMA_BENCH:-llama-bench}" -m "${MODEL}" -p 128 -n 64 -t 4 -o json \
        > "${OUT_DIR}/llama_bench_cpu_4t.json" || true
fi

echo "Saved raw results under ${OUT_DIR}"
