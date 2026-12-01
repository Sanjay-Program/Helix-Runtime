# Benchmark methodology

## Checkpoint and correctness

- Model: `holland202/tiny-stories-1m`
- Revision: `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`
- Weight SHA-256: `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`
- 1,018,624 parameters, F32, 5 layers, width 128, 4 heads, MLP 512,
  256-byte context, tied embeddings, identity UTF-8 byte tokenizer.
- Same Safetensors weights for native BDNA and PyTorch.
- Native parity gate: 38 logit vectors / 9,728 values, max absolute error
  `1.7166138e-5`, cosine similarity `0.999999999999929`, 38/38 top-1 and
  greedy-token agreements.
- The PyTorch benchmark's KV-cache path is independently checked against the
  pinned full-prefix reference before its timed cases. It uses CPU SDPA.
- The pinned model card lists weights under `CDLA-Sharing-1.0` and code under
  MIT. The card describes the run as self-tested/not independently reproduced;
  inference parity does not verify its training or generated-text quality.

The prompt corpus is intentionally fixed repeated ASCII `x` bytes. Every byte
maps to one tokenizer ID, so prompt bytes equal prompt tokens. This is a
synthetic throughput workload, not a representative language quality corpus.
Temperature is zero/greedy; EOS stopping is disabled to keep fixed step counts.

## Host and software

The inventory is retained in
[`environment.json`](../../benchmarks/results/competitive_20261201/environment.json).
It records an Intel Core i3-1125G4, four physical cores/eight logical CPUs,
Intel integrated graphics, 7.39 GiB visible RAM, Linux kernel
`7.3.4-100.fc43.x86_64`, GCC 16.2.0, CMake 4.4.4, and Python 3.14.9. The
governor was `powersave`. The inventory snapshot showed active swap/ZRAM and
approximately 1.8 GiB available memory; host load and memory changed later.
Thermal sensor readings were accessible; per-run frequency/temperature and
power were not synchronized with each sample.

The native Release build used `-O3 -fPIC -ffast-math -march=native
-funroll-loops -fomit-frame-pointer` (plus project warning flags). PyTorch was
`2.15.0+cpu`, one inter-op thread, MKLDNN available. The runtime environment
did not provide llama.cpp, ONNX Runtime, ORT GenAI, vLLM, or OpenVINO.
Charts were rendered with the already-installed Matplotlib 3.11.2 and NumPy
2.5.5.

## Metric definitions

- **Load:** wall time to construct and load a model with warm filesystem cache.
  Five warmups and ten measured samples.
- **Prefill:** wall time for prompt processing. Throughput is prompt byte-token
  count divided by median prefill seconds.
- **First token:** prefill plus retrieval/greedy selection of prompt logits.
- **Decode:** one cached model decode call, isolated from prefill. Throughput
  is the reciprocal of median per-call wall time. The prompt's greedy logits
  provide the first output token; N cached decode calls produce N subsequent
  tokens. It excludes detokenization and host-side request handling.
- **End-to-end:** prompt prefill, prompt-logit greedy selection, and exactly N
  cached decode calls. Model load, tokenizer setup, detokenization, and queue
  time are excluded.
- **CPU efficiency:** decode calls divided by process CPU core-seconds;
  process CPU time is measured independently around calls.
- **CPU utilization:** process CPU seconds divided by wall seconds times 100.
  Values may exceed 100% in multi-threaded tests.
- **Memory:** whole-process peak RSS from `getrusage`; runtime/interpreter and
  benchmark overhead are included.
- **Statistics:** raw repetitions are retained. The aggregate JSON reports
  median, arithmetic mean, population standard deviation, and nearest-rank
  p90/p95/p99. Tail percentiles from ten repetitions have limited statistical
  resolution.

## Repeatability and limitations

Native cases and the PyTorch one-thread rerun used five warmups and ten timed
repetitions. A separate PyTorch 1/2/4/8-thread matrix was completed. The
campaigns were not fully interleaved or isolated from other host processes.
Native absolute timings shifted materially between repeated campaigns; this
is evidence of instability, not something normalized away. The exact raw
samples are retained so new quiet-host runs can replace these provisional
comparisons.
Earlier native baselines, pre-end-to-end reruns, and PyTorch smoke outputs are
preserved under
[`exploratory/`](../../benchmarks/results/competitive_20261201/exploratory/).
They are not mixed into the final paired tables.

Cold-cache runs, controlled CPU frequency, power/energy, GPU execution,
operator-level profiling, context switching, hardware counter rates,
multi-request serving, and quality/perplexity were not measured.

## Reproduction

With the checkpoint and pinned `gpt.py` already available outside the
repository:

```bash
cmake -S . -B /tmp/helix-competitive-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=ON \
  -DBDNA_TINYSTORIES_MODEL=/path/to/model.safetensors \
  -DBDNA_TINYSTORIES_REFERENCE_DIR=/path/to/pinned/reference
cmake --build /tmp/helix-competitive-build --target bench_external_model -j2
python3 benchmarks/competitive/run_native_matrix.py \
  --binary /tmp/helix-competitive-build/bench_external_model \
  --weights /path/to/model.safetensors \
  --output benchmarks/results/competitive_run/native_tinystories_raw.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 benchmarks/competitive/bench_tinystories_torch.py \
  --weights /path/to/model.safetensors \
  --reference-dir /path/to/pinned/reference \
  --output benchmarks/results/competitive_run/pytorch_tinystories_raw.json \
  --threads 1,2,4,8 --warmups 5 --repetitions 10 \
  --load-warmups 5 --load-repetitions 10
python3 benchmarks/competitive/analyze_tinystories.py
python3 benchmarks/competitive/render_tinystories_charts.py
```

The shared configuration is
[`competitive_cpu.json`](../../benchmarks/configs/competitive_cpu.json).
Retain the hardware inventory and every raw JSON artifact. Do not compare
cross-runtime ratios if numerical parity, thread settings, prompt bytes, or
decode-step counts differ.
