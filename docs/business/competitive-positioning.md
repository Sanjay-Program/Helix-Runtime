# Competitive Positioning

| Dimension | Helix Runtime (Helix 3.4) | `llama.cpp` (`009a11332`) |
|---|---|---|
| Language & core size | C17 (`56` C/H files in `src/`+`include/`) | Large C/C++ ecosystem |
| Model coverage | Narrow (`Qwen3` verified; `qwen2` structural) | Broad (dozens of LLM families) |
| Hardware backends | CPU only (scalar, AVX2, AVX-512 VNNI) | CPU, CUDA, Metal, Vulkan, ROCm, SYCL, etc. |
| Production maturity | Experimental (`v0.1.0-experimental`) | Mature, widely deployed |
| Tested laptop `Q4_K_M` perf | Higher on tested `i3-1125G4` `0.6B/1.7B/4B` `4T` runs | Reference baseline |
| `0.6B` peak RSS (`ctx=512`) | `429.8–438.7 MiB` (`p16`), `412.1 MiB` (`--no-repack`) | `746.8 MiB` (`2T` ref) |

**Positioning:** Helix Runtime does **not** compete with `llama.cpp` on model breadth, GPU support, or production maturity. Its differentiator is a compact, readable C17 codebase demonstrating strong x86-64 AVX-512 VNNI + `p16` throughput and low resident memory on verified `Qwen3` workloads.
