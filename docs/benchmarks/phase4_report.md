# Phase 4 Benchmark and Validation Report

## Stage 0 baseline

Environment: x86_64 Intel Core i3-1125G4, 8 logical CPUs, GCC 16.2.0,
CMake 4.4.4, Release, one build job. Build flags include `-O3`, `-ffast-math`,
and project-wide `-march=native`.

Fresh configure/build:

```sh
cmake -S . -B /var/tmp/bdna-phase4 -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON \
  -DBDNA_LLAMA_MODEL=/path/to/pinned/model.safetensors \
  -DBDNA_LLAMA_CONFIG=/path/to/config.json \
  -DBDNA_LLAMA_REFERENCE_DIR=/path/to/pinned/reference
cmake --build /var/tmp/bdna-phase4 --parallel 1
ctest --test-dir /var/tmp/bdna-phase4 --output-on-failure --parallel 1
```

The local model cache contained a broken snapshot symlink, so the baseline
passed the matching content-addressed blob directly. Its SHA-256 matched the
pinned SmolLM checkpoint.

**Baseline result:** Release build passed; **16/16 CTests passed**. F32
reference parity, Q8 round-trip/budget, and Q8 quality tests were configured.
Phase 3 measured timing and memory baselines are in
[`QUANTIZATION_RESULTS.md`](./QUANTIZATION_RESULTS.md) and
[`PHASE3_MEMORY_BASELINE.md`](./PHASE3_MEMORY_BASELINE.md).

## Phase 4 CPU-kernel measurements

The raw three-run result is
[`smollm_f32_q8_model_kernels.json`](../../benchmarks/results/phase4/smollm_f32_q8_model_kernels.json).
It uses the same pinned SmolLM checkpoint, four prompt tokens, four decode
steps, one thread, independent processes, alternating F32/Q8 order, and one
warm-up per precision as the earlier Phase 3 benchmark.

| Precision | Load median | 4-token prefill median | 4-step decode median | Peak RSS median |
|---|---:|---:|---:|---:|
| F32 | 285.510 ms | 120.040 ms | 122.679 ms | 530,608 KiB |
| Q8 | 182.188 ms | 43.676 ms | 44.424 ms | 137,288 KiB |

The earlier Phase 3 medians were F32 273.089/127.589/127.042 ms and Q8
197.617/59.689/58.169 ms for load/prefill/decode. The Phase 4 build removes global `-march=native`, uses isolated AVX2 shared
kernels, and runtime-gated AVX-512/AVX2 model kernels. Q8 measurements are
faster than Phase 3 in this run; F32 prefill/decode are slightly faster while
load is similar. These are end-to-end observations, not a kernel-only
comparison, and should not be attributed solely to the new kernels because
the compiler and ISA build flags changed. Peak RSS remains consistent with the
earlier measurements, including the materially lower Q8 resident footprint.

## Context-capacity and memory measurements

The one-process-per-sample capacity sweep is in
[`smollm_context_scaling.json`](../../benchmarks/results/phase4/smollm_context_scaling.json).
It changes only `max_position_embeddings` in a temporary config and samples
after a fixed short prompt; it does not fill the whole context. Requested
allocation follows the expected linear KV-cache growth:

| Context capacity | F32 KV cache | F32 requested total | Q8 requested total |
|---:|---:|---:|---:|
| 128 | 5,898,240 B | 544,228,550 B | 141,607,622 B |
| 512 | 23,592,960 B | 561,924,806 B | 159,303,878 B |
| 1,024 | 47,185,920 B | 585,519,814 B | 182,898,886 B |
| 2,048 | 94,371,840 B | 632,709,830 B | 230,088,902 B |

Model-load RSS stays nearly flat in this short-prompt sweep because zeroed KV
pages are lazily committed. The separate full-context profiles
[`smollm_f32_memory.json`](../../benchmarks/results/phase4/smollm_f32_memory.json)
and
[`smollm_q8_memory.json`](../../benchmarks/results/phase4/smollm_q8_memory.json)
touch the configured context and recorded 627,388/233,164 KiB F32/Q8 RSS
with full-context prefill times of 100.43/57.02 seconds, respectively. All
Phase 4 raw results belong under
`benchmarks/results/phase4/`; earlier phase artifacts must not be overwritten.
