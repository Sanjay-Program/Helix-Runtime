# Helix Runtime 6.0 — `llama.cpp` / `vLLM` / `TensorRT-LLM` Comparison

## 1. Previously Recorded Matched CPU Baseline (`i3-1125G4`, `Qwen3-0.6B-Q4_K_M`)
*Historical project-reported measurements against pinned `llama.cpp` CPU reference:*

| Threads | Helix 3.3 vs `llama.cpp` PP | Helix 3.3 vs `llama.cpp` TG |
|---|---:|---:|
| 1T | 1.74–2.03× | 1.49× |
| 2T | 1.79–2.19× | 1.19–1.27× |
| 4T | 1.51–2.07× | 1.01–1.18× |

## 2. NVIDIA CUDA Matched Comparisons (`Helix` vs `llama.cpp CUDA`, `vLLM`, `TensorRT-LLM`)
| Runtime | Hardware | Status |
|---|---|---|
| Helix 6.0 CUDA | Ampere / Ada / Hopper / Blackwell | **NOT RUN** (no NVIDIA GPU / `nvcc`) |
| `llama.cpp` CUDA | Matched GPU, checkpoint, quant, ctx | **NOT RUN** |
| `vLLM` | Matched GPU, batch/concurrency | **NOT RUN** |
| `TensorRT-LLM` | Matched GPU, engine build | **NOT RUN** |

**Stretch targets (`1.2×` single-stream decode, `2–3×` concurrent throughput, `30%` lower VRAM) are UNVERIFIED until executed on physical NVIDIA hardware via [bench_helix60_matrix.sh](../../scripts/bench_helix60_matrix.sh).**
