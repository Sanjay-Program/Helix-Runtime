# Competitive CPU results

The measured comparison is limited to the exact TinyStories F32 checkpoint
listed in [methodology](BENCHMARK_METHODOLOGY.md). BDNA is native C, single
thread. PyTorch is CPU PyTorch 2.15.0 with one intra-op thread and a
parity-tested KV-cache implementation using SDPA. Both use identical ASCII
byte-token prompts and the same weights.

Timing cells show median / mean / population standard deviation, except first
token (median only); times are milliseconds. Throughput is input byte-tokens/s
or cached decode calls/s.
Ten measured repetitions follow five warmups. Decode step samples are
aggregated within each run. These figures are session-specific; host load
varied between campaigns.

| Prompt | Runtime | Prefill ms | Prefill tok/s | First token ms | Decode ms/step | Decode steps/s |
|---:|---|---:|---:|---:|---:|---:|
| 16 B | BDNA | 5.19 / 5.60 / 0.97 | 3,084 | 6.41 | 0.303 / 0.316 / 0.040 | 3,306 |
| 16 B | PyTorch | 7.15 / 7.18 / 0.74 | 2,237 | 6.71 | 4.513 / 4.727 / 0.841 | 222 |
| 64 B | BDNA | 21.03 / 21.22 / 0.67 | 3,044 | 19.98 | 0.325 / 0.340 / 0.040 | 3,073 |
| 64 B | PyTorch | 11.71 / 12.18 / 1.50 | 5,465 | 12.31 | 4.413 / 4.665 / 0.755 | 227 |
| 128 B | BDNA | 45.35 / 45.56 / 1.01 | 2,823 | 45.88 | 0.375 / 0.403 / 0.075 | 2,668 |
| 128 B | PyTorch | 19.87 / 20.68 / 2.00 | 6,442 | 20.79 | 4.861 / 5.060 / 0.720 | 206 |
| 192 B | BDNA | 75.54 / 75.17 / 3.05 | 2,542 | 74.34 | 0.433 / 0.461 / 0.098 | 2,308 |
| 192 B | PyTorch | 25.89 / 26.23 / 1.46 | 7,417 | 26.21 | 4.755 / 4.869 / 0.618 | 210 |
| 255 B | BDNA | 106.58 / 106.45 / 5.10 | 2,393 | 102.42 | 0.437 / 0.451 / 0.044 | 2,291 |
| 255 B | PyTorch | 35.19 / 36.10 / 2.16 | 7,246 | 35.62 | 5.181 / 5.194 / 0.466 | 193 |

## End-to-end and loading

The measured end-to-end span includes prompt prefill, prompt-logit greedy
selection, and the fixed number of cached decode calls. It excludes model load,
tokenization, text detokenization, and request queueing.

| Prompt / decode calls | BDNA median / mean / SD (ms) | PyTorch median / mean / SD (ms) | BDNA latency difference |
|---|---:|---:|---:|
| 16 B / 32 | 15.57 / 15.44 / 0.63 | 156.72 / 159.79 / 11.17 | 90.1% lower |
| 64 B / 32 | 33.04 / 33.07 / 1.49 | 160.34 / 163.75 / 17.58 | 79.4% lower |
| 128 B / 32 | 56.69 / 57.28 / 2.09 | 183.57 / 187.28 / 16.86 | 69.1% lower |
| 192 B / 32 | 86.88 / 87.21 / 2.80 | 180.80 / 182.63 / 10.16 | 51.9% lower |
| 255 B / 1 | 96.90 / 98.19 / 2.44 | 41.54 / 41.52 / 2.42 | 133.3% higher |

Warm-cache load medians are 8.00 ms for BDNA (90 samples across the matrix)
and 26.06 ms for PyTorch (10 one-thread samples). These include model
construction and weight loading, not only file I/O.

End-to-end, prefill, first-token, and per-step decode metrics use separate
timed repetitions. On this changing host, their independent medians need not
sum exactly (for example, the 255-byte end-to-end median is lower than its
separate prefill median); use the directly measured end-to-end series for
request latency.

`255 B` is the maximum prompt tested and has one cached decode call because
the model context is 256 byte tokens. Each case also selects one initial
greedy token from prompt logits, so N cached decode calls produce N+1 output
tokens. It is not a long-output generation test.
At 16 bytes, the 1/16/32/64/128-step matrix shows BDNA decode throughput
declining from 3,405 to 2,907 steps/s; PyTorch ranges from 229 to 226 steps/s
across those endpoints in the matched one-thread campaign.

![Prefill throughput](assets/tinystories_prefill.svg)

![Cached decode throughput](assets/tinystories_decode.svg)

![First-token latency](assets/tinystories_first_token.svg)

![End-to-end latency](assets/tinystories_end_to_end.svg)

![CPU utilization](assets/tinystories_cpu_utilization.svg)

## Model loading

Warm filesystem-cache load medians:

- BDNA: 8.00 ms across 90 samples (ten samples for each of nine cases).
- PyTorch: 26.06 ms across ten one-thread model-construction/load samples.

This includes each runtime's model construction and loading path, not just
disk reads. Cold-cache loading was not measured.

## Competitors

llama.cpp, ONNX Runtime, ONNX Runtime GenAI, vLLM, and OpenVINO were not
available in the detected local environment. A direct, numerically validated
conversion was not completed for any of them. They are **N/A**, not zero-speed
or inferred winners/losers. The model's custom byte-GPT checkpoint should not
be assumed to be a supported llama.cpp architecture just because some GPT
families exist in that project.
