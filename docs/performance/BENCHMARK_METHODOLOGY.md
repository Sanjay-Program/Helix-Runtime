# Benchmark Methodology (Helix Runtime 4.0)

*Consolidates and extends [benchmark_methodology.md](benchmark_methodology.md) for Helix 4.0 milestone gating.*

## Mandatory Record Fields
Every published benchmark JSON must record:
- Exact model path, byte size, quantization designation, and SHA-256 checksum.
- Context size, prompt length, generation length, batch size, thread count, KV-cache precision (`f16`/`f32`), attention mode (`standard`/`online`), and repack mode (`p16`/`--no-repack`).
- Compiler name/version, CMake build type & flags, runtime Git commit.
- External reference implementation and exact commit/build (currently `llama.cpp` `009a11332`, build `8737`).
- CPU model, core/thread count, cache sizes, scaling governor, `scaling_cur_freq`, thermal zone temperatures.
- Warmup count, repetition count, median, mean, stddev, min, max (and P95/P99 for serving milestones M3+).
- Peak RSS, PSS, USS, anonymous, and file-backed memory (`/proc/self/smaps_rollup`).

## Fairness & Regression Policy
1. Run Helix and reference binaries **sequentially** (never concurrently).
2. Never compare measurements taken in different CPU frequency regimes (e.g., `1.20 GHz` vs `2.00 GHz`) as though equivalent.
3. Never multiply independent speedup ratios into a combined claim.
4. Separate **prefill (`pp`)**, **decode (`tg`)**, **TTFT**, **memory**, and **numerical parity**.
5. Do not claim universal superiority over `llama.cpp` or other runtimes.
6. Regression gate (M1+): any single-request `0.6B`/`1.7B` median decode or prefill drop `> 5%` in a matched same-session run must be explained and explicitly accepted before merging.
7. Hardware not physically tested (AMD Zen, ARM64/NEON/SVE) must be labeled **`NOT TESTED`**.
8. Unprivileged RAPL (`energy_uj` permission denied) must be noted honestly rather than estimated.

## Reproducible Commands
```bash
python3 benchmarks/run_helix34_bench.py
HELIX_PROFILE=1 /tmp/bdna-baseline/helix --benchmark models/qwen3-0.6b/model.gguf \
  --threads 4 --ctx-size 512 --batch-size 32 --max-tokens 129 --kernel vnni --kv-type f16
```
