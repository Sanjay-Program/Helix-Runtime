# Bottleneck analysis

## What was measured

The benchmark measures end-to-end prefill and isolated cached decode-step
wall/CPU time. It does **not** time operators individually. `perf stat` could
not access the requested hardware/software counter events in this environment.
Therefore there is no evidence-based ranking of matrix multiplication,
attention, normalization, RoPE, MLP, logits projection, allocation, or copying.
No operator percentage or memory-operation percentage is reported.

| Requested question | Finding | Classification |
|---|---|---|
| Which five operators take the most time? | Not profiled | Not tested |
| What percent is memory operations? | Counters/operator attribution unavailable | Not tested |
| Is prefill a weak area? | Native BDNA prefill is slower than paired PyTorch for 64–255-byte prompts in the latest run | Measured, session-specific |
| Is cached decode a weak area? | BDNA is faster than the PyTorch KV-cache path in measured one-thread cases | Derived from measured results |
| Is eight-thread execution useful? | PyTorch's 8-thread result regressed substantially | Measured, cause inconclusive |

## Candidate investigations, not established bottlenecks

1. Profile attention and matrix operations separately during long-prompt
   prefill, because this is where BDNA's measured throughput falls behind.
2. Profile temporary-buffer traffic and allocation counts during prefill.
3. Compare full-prefix and cached execution on the same backend; the PyTorch
   benchmark uses SDPA and a custom KV-cache path.
4. Attribute logits projection and output sampling separately from model
   execution.
5. Collect hardware counters on a host where `perf` access is available.

These are follow-up measurements, not asserted explanations. Avoid optimizing
an individual operator until a profiler establishes its share of total time.
