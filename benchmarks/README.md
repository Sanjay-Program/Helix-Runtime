# BDNA benchmarks

This directory contains benchmark harnesses and historical raw results. The
results are evidence for their exact workload and environment, not general
runtime rankings.

## Principles

- Use the same checkpoint, tokenizer, precision, prompt, output length,
  context, thread count, hardware, compiler, flags, and measurement method for
  comparisons.
- Record full toolchain/build metadata and retain raw samples alongside any
  summaries.
- Run one benchmark/model process at a time on the low-memory development
  laptop; do not run reference and native model processes concurrently.
- Separate model quality, latency, throughput, memory, and load time. Do not
  collapse them into one score.
- Never overwrite prior phase data. Write new runs to a dated or otherwise
  unique directory under `benchmarks/results/`.
- Do not describe the repository's tests as MLPerf-compliant; this project
  does not claim that certification.

## Current reference workloads

- **SmolLM F32/Q8 short inference:** [`bench_smollm_precision.py`](./bench_smollm_precision.py)
  runs independent processes, one warm-up per precision, four fixed prompt
  tokens, four decode steps, and reports load/prefill/decode time and peak RSS.
  Example raw data:
  [`phase4/smollm_f32_q8_model_kernels.json`](./results/phase4/smollm_f32_q8_model_kernels.json).
  The fresh GCC 15.3.1 run is
  [`phase4/smollm_f32_q8_gcc1531_baseline.json`](./results/phase4/smollm_f32_q8_gcc1531_baseline.json).
- **SmolLM memory lifecycle:** [`phase3_memory_probe.c`](./phase3_memory_probe.c)
  reports process snapshots and model-owned allocation statistics, including
  optional full-context prefill. Historical Phase 4 outputs are in
  [`results/phase4/`](./results/phase4/).
- **TinyStories CPU comparisons:** historical scripts/results are retained in
  `benchmarks/competitive/` and `benchmarks/results/competitive_20261201/`.
  Their workloads and runtimes differ from SmolLM; do not compare the values
  as though they isolated runtime implementation.

See [REPRODUCIBILITY.md](./REPRODUCIBILITY.md) for build, test, and benchmark
commands and the interpretation limits.
