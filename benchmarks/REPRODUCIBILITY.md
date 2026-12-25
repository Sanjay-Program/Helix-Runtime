# Benchmark reproducibility

## Environment and inputs

The pinned SmolLM reference workload uses:

- Model: `HuggingFaceTB/SmolLM-135M`
- Revision: `1d461723eec654e65efdc40cf49301c89c0c92f4`
- Weight SHA-256:
  `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093`
- One thread; prompt token IDs `19556, 28, 905, 17`; four generated decode
  steps.
- Reference files: the matching Hugging Face snapshot containing
  `config.json` and tokenizer assets.

The paths below are examples for the development machine. Keep checkpoints
outside the repository and verify their revision/hash before running. Install
Fedora's PCRE2 development package (`pcre2-devel`) before CMake configuration.

## Fresh build and test baseline

Use the isolated Stage A build tree and one build job:

```sh
MODEL=/home/sanjay/.cache/huggingface/hub/blobs/da/daeead3e38de1c72e6a38c81d8e9dd71130aedebf9fa7873cece855a850abb00
CONFIG=/home/sanjay/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots/1d461723eec654e65efdc40cf49301c89c0c92f4/config.json
REFERENCE_DIR=/home/sanjay/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots/1d461723eec654e65efdc40cf49301c89c0c92f4

cmake -S . -B /var/tmp/bdna-next-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=ON \
  -DBDNA_LLAMA_MODEL="$MODEL" \
  -DBDNA_LLAMA_CONFIG="$CONFIG" \
  -DBDNA_LLAMA_REFERENCE_DIR="$REFERENCE_DIR"
cmake --build /var/tmp/bdna-next-build -j1
ctest --test-dir /var/tmp/bdna-next-build --output-on-failure --parallel 1
```

The 2026-12-01 user-provided run configured and built successfully with GCC
15.3.1/Python 3.14.10; sequential CTest passed 16/16 in 52.08 seconds. That
build predated the test-assertion fix below. The current CMake adds `-UNDEBUG`
to GNU/Clang test executables; a separate fresh Release build with assertions
active passed 16/16 tests under GNU 16.2.0 in 43.98 seconds after the initial
Stage B state-ownership refactor. Record the
compiler used when comparing test or benchmark runs.

The user reran the updated Fedora GCC 15.3.1 tree after the state refactor:
the incremental build completed and all 16 sequential CTests passed in 44.55
seconds.

## Short F32/Q8 timing benchmark

Do not overwrite an existing Phase 4 artifact. Create a unique dated result
directory, then run:

```sh
mkdir -p benchmarks/results/stageA_20261201
python3 benchmarks/bench_smollm_precision.py \
  --binary /var/tmp/bdna-next-build/test_llama_model \
  --weights "$MODEL" \
  --config "$CONFIG" \
  --output benchmarks/results/stageA_20261201/smollm_f32_q8.json \
  --runs 3
```

The script performs one warm-up per precision, then three independent samples
per precision in alternating F32/Q8 order. Each process loads the model,
prefills four tokens, decodes four steps, and emits load/prefill/decode time
and `getrusage` peak RSS. The JSON records host, CPU count, checkpoint hash,
prompt IDs, thread count, samples, and medians/min/max. Record compiler
version, CMake version, build flags, CPU model, OS/kernel, and relevant load
conditions alongside the result; they are not all embedded by the Python
script.

The earlier Phase 4 file has the same short workload but was collected with a
different compiler/build. Treat it as historical and do not claim a
kernel-only improvement from end-to-end timings.

The fresh run has now been captured at
[`phase4/smollm_f32_q8_gcc1531_baseline.json`](./results/phase4/smollm_f32_q8_gcc1531_baseline.json).
Its F32/Q8 medians were 616.984/341.032 ms load, 111.904/46.547 ms prefill,
110.847/43.207 ms four-step decode, and 530,144/136,904 KiB peak RSS. The
load ranges were wide (479.149-722.213 ms F32; 183.417-414.200 ms Q8) under
low available memory; use the raw sample spread and do not interpret this as
a controlled comparison with the older Phase 4 run.

## Full-context memory probe

The C probe expects the tokenizer JSON as its third positional argument.
It prints one JSON document to standard output. Run each precision serially:

```sh
TOKENIZER=/home/sanjay/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots/1d461723eec654e65efdc40cf49301c89c0c92f4/tokenizer.json
mkdir -p benchmarks/results/stageA_20261201

/var/tmp/bdna-next-build/phase3_memory_probe \
  "$MODEL" "$CONFIG" "$TOKENIZER" --full-context \
  > benchmarks/results/stageA_20261201/smollm_f32_memory.json
/var/tmp/bdna-next-build/phase3_memory_probe \
  "$MODEL" "$CONFIG" "$TOKENIZER" --q8 --full-context \
  > benchmarks/results/stageA_20261201/smollm_q8_memory.json
```

The probe samples process RSS/PSS/anonymous/file memory and system available
memory, and reports model-owned weights, metadata, KV cache, scratch, and
requested total. `--full-context` touches the configured context; short-prompt
capacity sweeps and full-context RSS are different workloads. Linux `/proc`
and glibc allocator fields are platform-specific; absent metrics must not be
presented as zero-cost allocations.

## Comparison and reporting requirements

For any cross-runtime result, pin and record the same model/checkpoint,
tokenizer, prompt, context, output length, precision, thread count, CPU/GPU,
runtime version, compiler, build flags, and measurement protocol. Run
competitors sequentially under comparable host load. Publish raw samples,
medians and spread, absolute and percentage changes, model-quality results,
and memory separately. No BDNA-versus-llama.cpp/vLLM/SGLang comparison is
claimed by the existing SmolLM benchmark.
