# CPU baseline status

**Run date:** 2026-12-01

**Classification:** measured locally; comparison is directional because the
host was shared and frequency/load varied.

## Hardware and build

- Intel Core i3-1125G4, 4 physical cores / 8 logical CPUs, AVX2 and AVX-512
  available; Intel integrated graphics.
- Linux `7.3.4-100.fc43.x86_64`; visible RAM 7.4 GiB. During this audit,
  the later machine snapshot recorded 0.87 GiB available, zram-backed swap
  with about 4.86 GiB in use, and 7.4 GiB configured zram capacity.
- CPU governor: `powersave`; `perf stat` hardware events were unavailable.
- Intel graphics device `8086:9a78` uses the `i915` driver; no GPU inference
  or compute-capability test was performed.
- Thermal zones were readable (roughly 40–44 C for CPU/package zones); kernel
  core/package throttling counters were zero at the snapshot. No synchronized
  before/after throttle delta was collected for each benchmark run.
- RAPL energy counters were readable, but no reliable per-process energy
  measurement was available; energy was not reported.
- GCC 16.2.0, CMake 4.4.4, Python 3.14.9; native build is Release with the
  project's `-O3 -ffast-math -march=native` flags.
- Pinned model: `holland202/tiny-stories-1m`, revision
  `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`, F32, SHA-256
  `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`.
- One thread, 5 warmups, 10 measured repetitions. Prompts are repeated ASCII
  `x` bytes; one byte equals one model token. This is a synthetic workload.

## Fresh one-thread comparison

These are medians from one native campaign and one PyTorch campaign, each with
the same weights, prompt bytes, decode count and pinned reference. Native and
PyTorch processes were run sequentially, not fully interleaved. `RSS` is
whole-process peak RSS; PyTorch includes interpreter/framework overhead.

| Prompt | BDNA prefill tok/s | PyTorch prefill tok/s | BDNA decode steps/s | PyTorch decode steps/s | BDNA / PyTorch end-to-end ms | Peak RSS BDNA / PyTorch MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 16 bytes / 32 steps | 3,276 | 2,063 | 3,290 | 210 | 16.14 / 154.18 | 17.5 / 258.1 |
| 64 bytes / 32 steps | 3,048 | 5,478 | 2,944 | 237 | 31.71 / 150.43 | 17.5 / 259.2 |
| 128 bytes / 32 steps | 2,676 | 7,059 | 2,667 | 226 | 56.41 / 159.62 | 17.5 / 261.0 |
| 192 bytes / 32 steps | 2,752 | 7,919 | 2,440 | 229 | 86.03 / 169.58 | 17.5 / 262.5 |
| 255 bytes / 1 step | 2,563 | 7,680 | 2,210 | 209 | 100.63 / 38.35 | 17.5 / 264.1 |

**Measured, narrow result:** BDNA's cached decode path was substantially faster
than this one-thread PyTorch reference in these TinyStories runs. BDNA lost
prefill throughput for 64–255-byte prompts; for the 255-byte prompt plus one
step, PyTorch had lower end-to-end latency. The process-RSS difference is not
an equivalent model-weight-memory comparison.

The earlier competitive campaign has different absolute timings and PyTorch
RSS. The retained per-run samples make the variance visible; do not average
across campaigns or claim general superiority from them. The primary earlier
report is [COMPETITIVE_COMPARISON.md](./COMPETITIVE_COMPARISON.md).

## Correctness and test status

- Full configured Release CTest: **16/16 passed** on the initial and final
  baseline builds for this audit.
- Reference test: 38 logit vectors / 9,728 values; max absolute error
  `1.7166138e-5`; top-1 and greedy token agreement 38/38.
- A new GEMV regression test exercises 5x9 (row and vector tails), 384x128,
  and 128x512 shapes against a scalar reference with an active explicit error
  check, including Release builds.
- Targeted UBSan `test_gemm`: passed.
- Historical full Debug/ASan issues remain open as documented in
  [TESTING.md](../development/TESTING.md); they are not covered by the Release
  pass.

## Profiling evidence

`perf stat` could not access hardware events. A separate Callgrind build with
AVX2-compatible flags profiled inference after model loading, for a 16-byte
prompt plus eight cached decode calls. It recorded 12,281,761 instruction
references; model-local GEMV accounted for 5,809,536 (47.3%). This is a
Callgrind instruction share from a profiling build, **not** a native wall-time
percentage or memory-traffic measurement.

Two candidate GEMV changes were evaluated then reverted:

- Dispatching through the existing AVX2 GEMV produced no consistent win and
  regressed prefill in most cases.
- A four-row portable unroll had pooled median prefill improvements of 5.6%
  at 128 bytes and 11.1% at 192 bytes, but only 2.1% at 255 bytes and under
  1.7% at 16/64 bytes. Pair results varied in direction, and the 255-byte
  cached-decode median regressed 5.9%. With three pairs, no controlled
  frequency, and a shared host, the general gain is inconclusive; the
  production change was reverted.

## Raw evidence

Raw repetitions and the Callgrind profile are retained in
[`phase1_cpu_audit_20261201`](../../benchmarks/results/phase1_cpu_audit_20261201/).
The hardware snapshot from the preceding campaign is
[`environment.json`](../../benchmarks/results/competitive_20261201/environment.json).
Reproduction commands and metric definitions are in
[BENCHMARK_METHODOLOGY.md](./BENCHMARK_METHODOLOGY.md).

## Not measured or not comparable

llama.cpp, ONNX Runtime / GenAI, OpenVINO, vLLM and other engines were not run
in this audit. No common-model track, quantized LLM, concurrent serving,
power/energy, cold-cache load, or operator memory-traffic comparison was
completed. These remain **not tested**, not inferred results.
