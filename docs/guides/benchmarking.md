# Benchmarking guide

The benchmarking rules are in
[benchmarks/README.md](../../benchmarks/README.md) and
[benchmarks/REPRODUCIBILITY.md](../../benchmarks/REPRODUCIBILITY.md). This page
is the practical quick path.

## Build

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
```

Record before running:

- CPU model, core/thread count, available memory, OS and kernel.
- Compiler version, CMake version, build type, and effective flags.
- Commit hash.
- Model name, revision, SHA-256, precision, and tokenizer.
- Thread count, prompt, context, output length, warm-up, and iterations.
- Host load and whether other processes were running.

## TinyStories native benchmark

Requires the pinned TinyStories checkpoint:

```bash
./build/bench_external_model /path/to/model.safetensors "Once upon a time" 32
```

The harness reports warm model load, prefill, prompt-to-first-token,
single-token decode, throughput, and peak process RSS. Read the source of
`benchmarks/bench_external_model.c` for the exact sampling count.

Full repeated comparison:

```bash
python3 benchmarks/competitive/run_native_matrix.py \
  --binary build/bench_external_model \
  --weights /path/to/model.safetensors \
  --output benchmarks/results/new_run/native_tinystories_raw.json

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 benchmarks/competitive/bench_tinystories_torch.py \
  --weights /path/to/model.safetensors \
  --reference-dir /path/to/pinned/reference \
  --output benchmarks/results/new_run/pytorch_tinystories_raw.json \
  --threads 1,2,4,8 --warmups 5 --repetitions 10 \
  --load-warmups 5 --load-repetitions 10

python3 benchmarks/competitive/analyze_tinystories.py
```

## SmolLM F32/Q8 benchmark

Requires the pinned SmolLM checkpoint, config, and tokenizer JSON:

```bash
python3 benchmarks/bench_smollm_precision.py \
  --binary build/test_llama_model \
  --weights /path/to/model.safetensors \
  --config /path/to/config.json \
  --output benchmarks/results/new_run/smollm_f32_q8.json \
  --runs 3
```

Memory probe:

```bash
./build/phase3_memory_probe \
  /path/to/model.safetensors /path/to/config.json /path/to/tokenizer.json \
  --full-context > benchmarks/results/new_run/smollm_f32_memory.json
./build/phase3_memory_probe \
  /path/to/model.safetensors /path/to/config.json /path/to/tokenizer.json \
  --q8 --full-context > benchmarks/results/new_run/smollm_q8_memory.json
```

The probe is serial and can take a long time at full context on low-memory
hosts. Run one precision at a time.

## Reporting rules

- Report prefill and cached decode separately. They are different metrics.
- Label "tokens/s", "byte-tokens/s", and "decode steps/s" precisely.
- Include medians, ranges, and sample counts. Keep raw JSON.
- Report correctness alongside speed.
- Do not overwrite historical results under `benchmarks/results/`.
- Do not compare different models, precisions, thread counts, or prompt lengths
  as if they were equivalent.
- Do not claim a win against another runtime without a fair, same-model,
  reproducible measurement. The existing repository has no such comparison
  for llama.cpp, ONNX Runtime, vLLM, or OpenVINO.
