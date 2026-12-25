# Phase 3 Memory Baseline

## Baseline environment

| Field | Value |
|---|---|
| Hardware | Intel Core i3-1125G4, 4 cores / 8 logical CPUs, Intel UHD integrated graphics |
| OS | Fedora Linux, x86_64 |
| Installed RAM | 7.4 GiB reported by Linux; user target is an 8 GB system |
| Swap | 7.4 GiB configured; swap was already in use during this audit |
| Compiler | GCC 16.2.0 |
| Build | Fresh CMake Release tree under `/var/tmp`, single-job build policy |
| Model | `HuggingFaceTB/SmolLM-135M@1d461723eec654e65efdc40cf49301c89c0c92f4` |
| Checkpoint SHA-256 | `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093` |
| Precision | F32 and symmetric per-output-channel INT8 |
| Context / budget | 2,048 tokens / 1 GiB runtime-managed limit |
| Threads | 1 for the recorded SmolLM measurements |

## Initial Phase 3 safety baseline

- Original/current branch before Phase 3: `main`; repository was three commits
  ahead of `origin/main`.
- Six tracked files had uncommitted Phase 2 work; no staged changes existed.
- Existing untracked Phase 2 benchmark reports, parity tests, and eight
  root-level test executables were preserved.
- No commit or push was made.
- CTest in the repository's existing `build/` directory could not start because
  test executables were absent. This is recorded as a baseline limitation, not
  as a test failure in runtime behavior.
- The existing Release build in `/tmp/bdna-phase2-smollm` passed all 14
  configured tests before Phase 3 implementation. This suite included SmolLM
  reference parity. Optional TinyStories external/reference tests were not
  configured because their pinned cache was unavailable.

## Final Phase 3 validation

- Fresh single-job Release build completed in
  `/var/tmp/bdna-phase3-baseline`.
- All 16 configured CTest entries passed, including SmolLM F32 reference
  parity, Q8 format/budget tests, and Q8 reference quality.
- Optional TinyStories external/reference tests remained unavailable because
  the pinned checkpoint was not in the active cache.
- Python syntax checks and `git diff --check` passed.
- The Q8 format test passed in a separate AddressSanitizer and
  UndefinedBehaviorSanitizer Debug build.

## Existing directional inference measurement

The following is a Phase 2 measurement carried forward to establish the F32
baseline. It is not a per-phase memory profile:

| Metric | Baseline |
|---|---:|
| Warm-cache model load median | 503.1 ms |
| Prefill prompt | 4 tokens (`Hello, world!`) |
| Prefill median | 120.5 ms (33.2 tokens/s) |
| Cached decode | 4 tokens |
| Decode median | 121.3 ms (33.0 tokens/s) |
| Whole-process peak RSS | 622,200 KiB |
| Model F32 tensor bytes | 538,060,032 bytes (513.13 MiB) |
| KV cache capacity bytes | 94,371,840 bytes (90 MiB) |

Raw Phase 2 samples are in
[`smollm_native_raw.json`](../../benchmarks/results/phase2_llama_20261201/smollm_native_raw.json).
Do not interpret the process peak RSS as weight memory. The F32 tensor byte
count is checkpoint payload; Linux RSS includes the native process, its
libraries, allocator overhead, model tensors, caches, scratch, and other
resident pages. The loader's temporary BDM1 file may also occupy tmpfs-backed
system memory without appearing in the loading process's RSS.

## Measured memory profiles

`phase3_memory_probe` samples `/proc/self/status`,
`/proc/self/smaps_rollup`, `getrusage`, glibc `mallinfo2`, `/proc/meminfo`, and
`/tmp` occupancy. A monitor samples load peaks every 10 ms, so brief peaks may
be missed; procfs sampling adds small measurement overhead. Full-context
profiles prefilled 2,048 repeated prompt tokens in one native process without a
concurrent reference model.

The first Phase 3 profile captured the pre-optimization loader. It wrote a
checkpoint-sized BDM1 temporary file to tmpfs: `/tmp` occupancy rose by
525,464 KiB (about 513.1 MiB) from its starting level. The direct Safetensors
loader no longer writes that file; current F32 and Q8 profiles show no
measurable `/tmp` increase during load.

| Metric | Initial F32 path | Direct F32 path | Direct Q8 path |
|---|---:|---:|---:|
| Model payload bytes (Q8 includes row scales and F32 norms) | 538,060,032 | 538,060,032 | 135,439,104 |
| Metadata bytes requested | Not instrumented | 43,206 | 43,206 |
| KV cache bytes | 94,371,840 | 94,371,840 | 94,371,840 |
| Scratch bytes requested | Not instrumented | 234,752 | 234,752 |
| Total model bytes requested (incl. metadata) | Not instrumented | 632,709,830 | 230,088,902 |
| Model-owned allocation count | Not instrumented | 559 | 770 |
| Model-loaded VmRSS | 534,268 KiB | 534,300 KiB | 140,164 KiB |
| Full-context VmRSS | 627,248 KiB | 627,344 KiB | 233,228 KiB |
| `getrusage` peak RSS at full context | 626,672 KiB | 626,744 KiB | 232,840 KiB |
| Sampled `/tmp` increase during load | 525,464 KiB | 0 KiB | 0 KiB |
| Full-context prefill duration | 71.938 s | 81.459 s | 45.846 s |
| VmRSS after model and tokenizer unload | 6,952 KiB | 7,048 KiB | 7,192 KiB |

The model's 272 weights and current metadata allocation sizes are obtained
through `bdna_model_get_memory_stats`. F32 requested weight+cache+scratch bytes
are 632,666,624, excluding metadata; the conservative budget uses 239,360
scratch bytes instead of the 234,752 actually requested. Q8 uses
135,439,104 weight bytes and reduces weight storage by 74.8% and total model
bytes requested by 63.6% versus F32. Full-context process RSS is a whole-process
measurement, not the model payload size.

The initial and optimized raw profiles are
[`f32_baseline.json`](../../benchmarks/results/phase3_memory/f32_baseline.json),
[`f32_direct_load.json`](../../benchmarks/results/phase3_memory/f32_direct_load.json),
[`q8_baseline.json`](../../benchmarks/results/phase3_memory/q8_baseline.json),
and
[`q8_direct_load.json`](../../benchmarks/results/phase3_memory/q8_direct_load.json).
`MemAvailable` is system-wide and includes unrelated host activity; it is not
attributable solely to the profiled process or a process memory limit.

## F32 versus Q8 benchmark

Five sequential single-process samples per precision were taken after one
warm-up per precision, alternating F32/Q8 order. Each run loads the model,
prefills four tokens from `Hello, world!`, then decodes four steps. The samples
were captured on a shared host and are directional, not a general performance
claim.

| Median metric | F32 | Q8 | Q8 change |
|---|---:|---:|---:|
| Load | 273.089 ms | 197.617 ms | 27.6% lower |
| Four-token prefill | 127.589 ms | 59.689 ms | 53.2% lower |
| Four cached decode steps | 127.042 ms | 58.169 ms | 54.2% lower |
| Process peak RSS | 530,680 KiB | 137,208 KiB | 74.1% lower |

The run harness no longer clears the full KV allocation on reset, so prompt-
only peak RSS is lower than the historical Phase 2 benchmark, which included
full-cache clearing. At actual full context, both precisions materialize the
F32 KV cache; the Q8 model's weights still produce a lower process RSS. Full-
context timing is from one profile per precision and should not be treated as
a controlled throughput comparison.

Raw benchmark runs and metadata:
[`smollm_f32_q8_benchmark.json`](../../benchmarks/results/phase3_memory/smollm_f32_q8_benchmark.json).

Do not treat runtime-managed allocation accounting as total process memory.
System-wide available memory and process RSS are separate measurements.
