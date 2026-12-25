# Benchmark methodology

See also [docs/benchmarks/BENCHMARK_METHODOLOGY.md](../benchmarks/BENCHMARK_METHODOLOGY.md)
for the TinyStories comparison campaign and the
[BENCHMARKING guide](../guides/benchmarking.md) for commands.

## Required metadata

Every result must record:

1. CPU model, physical/logical core count, memory, OS, kernel.
2. Compiler and version, CMake version, build type, effective flags.
3. Commit hash.
4. Model name, revision, SHA-256, precision, architecture.
5. Tokenizer and prompt (or prompt token IDs), context length, output length.
6. Thread count and thread-affinity settings.
7. Warm-up iterations and measured iterations.
8. Host load, background processes, and CPU frequency governor if relevant.
9. Measurement clock (`CLOCK_MONOTONIC`) and memory metric (`getrusage` peak
   RSS, `/proc` snapshots).
10. Raw per-sample values, not only aggregates.

## Metric definitions

| Metric | Definition |
|---|---|
| Load | Wall time to construct and load the model with stated filesystem cache state |
| Prefill | Wall time to process the prompt; report tokens/s or byte-tokens/s with the unit stated |
| First token | Prefill plus selection of the first output token from prompt logits |
| Cached decode step | One decode call that appends one token and computes logits |
| End-to-end | Prefill + greedy selection + N decode calls; state exclusions explicitly |
| Memory | Whole-process peak RSS unless labelled otherwise |
| CPU efficiency | Work divided by process CPU seconds |
| Quality | Reference error, top-1 agreement, perplexity, or greedy match |

Never present "decode steps/s" and "prefill tokens/s" as the same quantity.
Never compare a short-prompt load-time number with a full-context RSS number.

## Reporting

- Keep raw samples next to summaries.
- Report median, range, and sample count. Tail percentiles need enough samples
  to be meaningful.
- Report absolute and percentage differences, and what they do not isolate.
- State session variability honestly. The existing TinyStories runs ran on a
  shared laptop with changing load.
- Publish comparison only when both runtimes use the same checkpoint,
  tokenizer, precision, prompt, context, thread count, and protocol.
- The repository currently has no fair comparison against llama.cpp, ONNX
  Runtime, vLLM, or OpenVINO. Availability of those runtimes was not
  established and no conversion/parity test was completed.

## Existing harnesses

| Harness | Purpose |
|---|---|
| `benchmarks/bench_external_model.c` | TinyStories load/prefill/decode/RSS |
| `benchmarks/competitive/run_native_matrix.py` | Native TinyStories prompt/decode matrix |
| `benchmarks/competitive/bench_tinystories_torch.py` | PyTorch reference/KV-cache benchmark |
| `benchmarks/bench_smollm_precision.py` | SmolLM F32/Q8 independent-process timing |
| `benchmarks/phase3_memory_probe.c` | Model-owned and process memory snapshots |
| `benchmarks/bench_gemm.c`, `bench_memory.c`, etc. | General kernel/memory harnesses |

Raw historical results live under `benchmarks/results/` and must not be
overwritten.
