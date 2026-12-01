# BDNA / Helix Runtime competitive CPU comparison

## Executive result

**Measured, narrow scope:** on the pinned 1,018,624-parameter TinyStories F32
checkpoint, BDNA's native single-threaded C implementation used 17.3–17.7 MiB
peak process RSS and delivered 2,291–3,306 cached decode steps/s across the
measured prompts. A one-thread PyTorch reference path with an equivalent,
parity-tested KV cache delivered 193–239 decode steps/s and used 277.8 MiB
peak process RSS in its process. The paired decode ratio was 10.98–14.92x for
these runs. The result is **not** evidence that BDNA beats llama.cpp, ONNX
Runtime, vLLM, or PyTorch generally.

BDNA did not win prefill on four of five prompt sizes in the latest one-thread
pairing: it measured 0.33–0.56x PyTorch's prefill throughput for 64–255-byte
prompts, and 1.38x for 16 bytes. The paired sessions ran under a changing,
shared host load; an earlier run produced materially different absolute
latencies. Treat the observed ratios as directional and reproduce on a
quiescent host before making a product-level claim.

## Scope and evidence labels

- **Measured:** directly recorded by the native benchmark or PyTorch harness.
- **Derived:** computed from retained raw samples using the metric definitions
  below.
- **Unsupported / unavailable:** no valid local measurement or compatible
  implementation was established.
- **Not tested:** no measurement was attempted or completed.
- **Inconclusive:** observed but too variable or insufficiently controlled for
  a conclusion.

This report covers Track A only: exact TinyStories weights, F32, byte tokens,
256-byte context, deterministic greedy behavior, single request. There is no
Track B common-model result. BDNA currently supports this specific architecture,
not the common Llama-family architecture needed for the planned multi-engine
comparison.

## Measured comparison: TinyStories F32, 1 thread

Ten measured repetitions after five warmups. The count column is cached decode
calls after prompt prefill; the initial prompt-logit argmax is outside the
isolated decode timing. Each case emits the initial greedy token plus one token
per cached decode call. Timings are wall clock; throughput is derived from
median step latency. `RSS` is whole-process peak resident set, not weight-only
memory.

| Prompt bytes/tokens | Decode calls | BDNA prefill tok/s | PyTorch prefill tok/s | BDNA decode tok/s | PyTorch decode tok/s | Decode ratio BDNA/PyTorch | BDNA/PyTorch peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 3,084 | 2,237 | 3,306 | 222 | 14.92x | 17.32 / 277.78 MiB |
| 64 | 32 | 3,044 | 5,465 | 3,073 | 227 | 13.56x | 17.45 / 277.78 MiB |
| 128 | 32 | 2,823 | 6,442 | 2,668 | 206 | 12.97x | 17.45 / 277.78 MiB |
| 192 | 32 | 2,542 | 7,417 | 2,308 | 210 | 10.98x | 17.45 / 277.78 MiB |
| 255 | 1 | 2,393 | 7,246 | 2,291 | 193 | 11.87x | 17.45 / 277.78 MiB |

Memory reduction in this comparison is derived from process RSS: approximately
93.8% for the 16-byte/32-step case. It includes PyTorch interpreter/runtime
overhead, so it is a process-footprint result, not a claim that the model's
weights themselves require 93.8% less memory.

### Derived ratios and percentage differences

Speed ratios are BDNA throughput divided by PyTorch throughput. Latency
improvement is `(PyTorch latency - BDNA latency) / PyTorch latency * 100`;
positive values mean BDNA had lower latency. Memory reduction is computed from
whole-process peak RSS.

| Prompt / decode calls | Prefill speed ratio | Decode speed ratio | First-token latency improvement | End-to-end latency improvement | Peak RSS reduction | Decode CPU-efficiency ratio |
|---|---:|---:|---:|---:|---:|---:|
| 16 B / 32 | 1.38x | 14.92x | +4.5% | +90.1% | 93.8% | 14.85x |
| 64 B / 32 | 0.56x | 13.56x | -62.2% | +79.4% | 93.7% | 13.64x |
| 128 B / 32 | 0.44x | 12.97x | -120.6% | +69.1% | 93.7% | 12.53x |
| 192 B / 32 | 0.34x | 10.98x | -183.6% | +51.9% | 93.7% | 10.52x |
| 255 B / 1 | 0.33x | 11.87x | -187.6% | -133.3% | 93.7% | 11.53x |

### Loading and first token

| Measurement | BDNA native C | PyTorch CPU, 1 thread | Evidence / interpretation |
|---|---:|---:|---|
| Warm-cache model load | median 8.00 ms over 90 samples from nine native cases | median 26.06 ms, 10 samples | Measured; 3.26x load-speed ratio (69.3% lower latency); Python construction plus Safetensors loading included |
| Prompt-to-first-token, 16-byte/32-step case | 6.41 ms | 6.71 ms | Measured; 4.5% lower BDNA latency in this run |
| Prompt-to-first-token, 128-byte/32-step case | 45.88 ms | 20.79 ms | Measured; BDNA was slower |
| End-to-end, 16-byte prompt / 32 decode calls | 15.57 ms | 156.72 ms | Measured; 90.1% lower BDNA latency |
| End-to-end, 255-byte prompt / 1 decode call | 96.90 ms | 41.54 ms | Measured; BDNA was slower |
| Cold filesystem-cache load | N/A | N/A | Not run; cache-dropping was not used |

The host was shared and its utilization/frequency varied over the work. A
second native pass was substantially slower than its first pass, even though
the recorded load average was lower. The raw per-run dispersion and the
different absolute results are retained; they are not averaged across runs to
hide this variation.

## Final scorecard

| Metric | BDNA | PyTorch | llama.cpp | ONNX Runtime | ORT GenAI | vLLM / OpenVINO |
|---|---|---|---|---|---|---|
| TinyStories compatibility | Verified against pinned reference | Verified reference plus benchmark KV-cache parity | Unsupported / not established for exact checkpoint | Not tested; runtime absent | Not tested; runtime absent | Not locally available / not tested |
| Warm model load | 8.00 ms median, derived across 90 samples | 26.06 ms median, 10 samples | N/A | N/A | N/A | N/A |
| Prefill | 2,393–3,356 byte-tokens/s | 2,146–7,417 byte-tokens/s | N/A | N/A | N/A | N/A |
| Cached decode | 2,291–3,306 steps/s | 193–239 steps/s | N/A | N/A | N/A | N/A |
| First-token latency | 6.41 ms (16-byte case); 45.88 ms (128-byte case) | 6.71 ms; 20.79 ms respectively | N/A | N/A | N/A | N/A |
| Peak process RSS | 17.32–17.70 MiB | 277.78 MiB in matched 1-thread run | N/A | N/A | N/A | N/A |
| Model-weight / KV / scratch memory separately | Not isolated | Not isolated | N/A | N/A | N/A | N/A |
| CPU efficiency, decode | 2,190–3,199 steps/core-second | 200–240 steps/core-second | N/A | N/A | N/A | N/A |
| Thread scaling | Single-thread implementation | 1/2/4/8 tested; 8 threads regressed badly | N/A | N/A | N/A | N/A |
| Quantization | Not supported for this checkpoint | Not compared | N/A | N/A | N/A | N/A |
| Concurrent serving | Not tested | Not tested | N/A | N/A | N/A | N/A |
| Numerical accuracy | Maximum absolute error `1.7166138e-5`; exact tested greedy IDs | Reference | N/A | N/A | N/A | N/A |

No composite winner is assigned. BDNA's measured strengths are low process
RSS and cached decode speed versus this one-thread PyTorch execution path.
PyTorch is faster for longer-prompt prefill in the latest paired sample.

## Other engines and common-model track

The local inventory found no `llama-bench`, `llama-cli`, ONNX Runtime,
ONNX Runtime GenAI, vLLM, or OpenVINO installation. No large packages or model
conversions were attempted. The exact TinyStories checkpoint is a custom
byte-GPT configuration; compatibility with llama.cpp or a GenAI model workflow
was not demonstrated. ONNX execution was not attempted because neither a
correct export nor an installed runtime was available.

Track B remains **unsupported/incomplete**: BDNA has no verified Llama-family
architecture/tokenizer/weight adapter, so selecting a popular 0.5B–1.5B model
and comparing it would violate the same-model requirement. No direct comparison
to llama.cpp, ONNX Runtime, vLLM, or OpenVINO is claimed.

## Cost, power, and practical configuration

Energy and cost were **not measured or estimated**. RAPL package counters were
visible, but they account for the shared host rather than the benchmark
process; no reliable per-process power isolation was available. No provider
prices, rupees/token, tokens/watt, or cost-per-million-token numbers are
presented. There was no GPU benchmark environment.

The measured configuration is a small 1M-parameter model and does not establish
what larger models BDNA can realistically run. Memory capacity alone is not
evidence of architecture compatibility, acceptable speed, or usable quality.

## Visualization coverage

Generated charts cover prefill, cached decode, first-token latency, measured
end-to-end latency, peak process RSS, CPU utilization, and PyTorch thread
scaling. Precision-versus-performance, model-size-versus-memory, and
speed-versus-quality charts are not meaningful from one F32 model with no
quantized or task-quality measurements; these are explicitly not tested rather
than filled with invented points.

## Answers to the requested questions

| # | Question | Finding | Classification |
|---:|---|---|---|
| 1 | Is BDNA faster than PyTorch on TinyStories? | No blanket win: BDNA won 16-byte prefill and cached decode; PyTorch won 64–255-byte prefill. | Inconclusive overall; measured per case |
| 2 | Is BDNA more memory-efficient than PyTorch? | Peak process RSS was about 17 MiB vs 278 MiB; weights and runtime overhead were not separated. | Measured / derived |
| 3 | Is BDNA faster than llama.cpp on an identical model? | No compatible, parity-validated llama.cpp run. | Unsupported / not tested |
| 4 | Is BDNA more memory-efficient than llama.cpp? | No valid memory comparison. | Not tested |
| 5 | How does BDNA compare with ONNX Runtime? | No ONNX export or installed runtime; no result. | Not tested |
| 6 | Does BDNA scale with more CPU threads? | This BDNA path is single-threaded. PyTorch prefill improved to four threads in one case; eight threads regressed. | Measured for PyTorch; unsupported for BDNA |
| 7 | Better prefill or decode? | The strongest relative result is cached decode (10.98–14.92x over this PyTorch path); long-prompt prefill is weaker. | Derived |
| 8 | Which operators consume the most time? | No operator-level profile was collected. | Not tested |
| 9 | What share is memory operations? | No counter or profiler evidence to calculate a share. | Not tested |
| 10 | Strongest measured advantage? | Lower process RSS and higher cached decode throughput versus this one-thread PyTorch implementation. | Derived; narrow scope |
| 11 | Weakest measured area? | Native BDNA prefill at 64–255-byte prompts in the latest pairing. | Measured |
| 12 | Largest optimization opportunity? | Prioritize profiling/optimizing multi-token prefill; no specific kernel can be named before profiling. | Engineering recommendation; impact unestimated |
| 13 | Missing competitor features? | Common architectures/tokenizers, GGUF, quantization, multi-thread execution, batching/serving, and GPU execution. | Verified in compatibility inventory |
| 14 | What model size can BDNA realistically run here? | Only the 1.02M-parameter, 4.08 MB TinyStories checkpoint was measured. Larger capability is unknown. | Measured / not tested |
| 15 | Which architecture should come next? | Evaluate a small Llama-family architecture only after validating exact tokenizer, checkpoint/license, reference parity, and CPU feasibility. This is a candidate, not a benchmark result. | Recommendation |
| 16 | What should be optimized before GPU development? | Add stable profiling and improve/measure CPU prefill and threading first; do not optimize a guessed operator. | Recommendation |
| 17 | Is a competitive advantage established? | Only a narrow advantage against the tested PyTorch path for process footprint and cached decode; no general competitive advantage is proven. | Inconclusive beyond this comparison |
| 18 | What is too incomplete for conclusions? | Other engines, common-model track, quantization/quality, energy/cost, cold loads, operator profiling, serving, and larger-model capacity. | Not tested / unsupported |

## Reproducibility and companion reports

- [CPU results](COMPETITIVE_CPU_RESULTS.md)
- [Memory comparison](MEMORY_COMPARISON.md)
- [CPU efficiency](CPU_EFFICIENCY.md)
- [Quantization results](QUANTIZATION_RESULTS.md)
- [Thread scaling](THREAD_SCALING.md)
- [Bottleneck analysis](BOTTLENECK_ANALYSIS.md)
- [Optimization experiments](OPTIMIZATION_EXPERIMENTS.md)
- [Benchmark methodology](BENCHMARK_METHODOLOGY.md)
- [Machine-readable results and raw samples](../../benchmarks/results/competitive_20261201/)
- [Charts](assets/)
