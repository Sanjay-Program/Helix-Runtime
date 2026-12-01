# Pretrained CPU Benchmark and Numerical Results

Measured: 2026-12-01. Results belong to the named host/compiler/checkpoint and
should not be interpreted as a comparison with another inference runtime.

## Model, hardware, and build

- Model: `holland202/tiny-stories-1m` at commit
  `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; 1,018,624 trained F32
  parameters, 43 tensors, byte-level tokenizer, 256-token context.
- Checkpoint: 4,078,168-byte Safetensors F32 file;
  SHA-256 `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`.
- CPU: Intel 11th Gen Core i3-1125G4 @ 2.00 GHz; 4 cores / 8 threads.
- System: Linux, Freedesktop SDK 26.08, x86-64; 7.39 GiB visible RAM.
- Compiler: GCC 16.2.0; CMake Release; effective flags include
  `-Wall -Wextra -O3 -fPIC -ffast-math -march=native -funroll-loops
  -fomit-frame-pointer`.
- Model compute is a single-threaded portable-C loop using the host compiler's
  native ISA selection. This is not a comparison of SIMD paths or thread counts.
- Model precision: F32; configured model-memory limit: 32 MiB.

## Methodology and measurements

`bench_external_model` performs one discarded model-load warmup for the file
cache, then takes seven model-load samples; it warms prefill once and reports
seven prefill and prompt-to-first-token samples. It warms one decode step, then
reports the median, mean and population standard deviation of 224 single-token
decode calls (7 sequences × 32 tokens). The first token is chosen greedily from
the prompt logits. Wall-clock time uses `CLOCK_MONOTONIC`; peak RSS uses
`getrusage(RUSAGE_SELF)`. Decode latency excludes prefill, sampling and
detokenization. Prefill rate is prompt bytes divided by prefill time.

All time values below are milliseconds; each is median / mean / standard
deviation across its seven repetitions (decode aggregates 224 token steps).
Load time has seven measured samples following one discarded warm-file-cache
load. Peak RSS is process high-water RSS across the run.

| Prompt | Decode | Warm model load | Prefill | Prefill bytes/s | Prompt-to-first-token | Single-token decode | Decode tokens/s | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 bytes | 32 | 5.299 / 5.387 / 0.146 | 2.952 / 2.972 / 0.057 | 5,420 | 2.969 / 2.984 / 0.047 | 0.189 / 0.197 / 0.028 | 5,301 | 13,200 KiB |
| 128 bytes | 32 | 5.401 / 5.389 / 0.119 | 26.535 / 26.973 / 0.953 | 4,824 | 26.723 / 26.957 / 0.720 | 0.227 / 0.234 / 0.027 | 4,413 | 13,200 KiB |
| 255 bytes | 1 | 5.235 / 5.333 / 0.249 | 58.789 / 60.144 / 4.029 | 4,338 | 58.676 / 58.321 / 1.512 | 0.262 / 0.263 / 0.003 | 3,821 | 13,200 KiB |

Tokenizer initialization is approximately 0–1 microsecond for the identity
byte tokenizer. Tokenization is intentionally outside prefill timing.
Generation/decode is limited by the model's 256-byte context. The 255-byte
measurement includes one decode step.

## Independent numerical comparison

Reference: the same checkpoint loaded with `safetensors` into its pinned,
published `gpt.py`, evaluated using CPU PyTorch 2.15.0. Sampling is disabled;
the reference evaluates complete prefixes independently at each token and
BDNA reuses its native KV cache.

- Prompts: 3-byte English; 16-byte English; punctuation and newline; Tamil plus
  emoji; and a 255-byte near-context-limit input.
- Tokenization: **5/5 exact byte-token sequences**.
- Compared: **38 vectors / 9,728 F32 logit values**, consisting of prefill
  logits plus eight successive cached decode steps for each of the first four
  prompts and one cached step for the 255-byte prompt.
- Maximum absolute error: **1.7166138e-5**.
- Mean absolute error: **2.0393485e-6**.
- Maximum relative error: **5.9465378e-4**, excluding reference magnitudes
  `<=1e-6`.
- Cosine similarity across all compared logits:
  **0.999999999999929**.
- Per-vector top-1 agreement: **38/38**.
- Top-five-set agreement: **190/190**.
- Greedy token agreement: **38/38**.
- Exact-equal F32 elements: **989/9,728**; the remaining elementwise
  differences are small floating-point accumulation/order differences,
  bounded by the reported maximum absolute error.

The test gates every logit vector at absolute error `<=1e-4` and checks exact
greedy-token agreement. Numerical parity validates this inference path and
weight mapping, not the model card's training or data-quality claims.

## Generated output

An actual 96-byte greedy continuation for `"Once upon a time"` was:

> , there was a little girl named Lily. She loved to play with her friends. One day, Lily went to

This is a functional smoke example, not a quality evaluation.

## Reproduction

See [build instructions](../development/BUILDING.md). Supply model assets
outside the repository and configure:

```bash
-DBDNA_TINYSTORIES_MODEL=/path/to/model.safetensors
-DBDNA_TINYSTORIES_REFERENCE_DIR=/path/to/pinned/reference
```

The CMake tests use the same test checkpoint. A separate CMake build with
AddressSanitizer and UndefinedBehaviorSanitizer tested BDM1 loading,
Safetensors malformed-file cases, extreme finite weights, and inference.

## Limitations

This is a small, CPU-only, single-model baseline without an established
competitor or power meter. Warm filesystem cache and this host's `-march=native`
Release build matter; results cannot be generalized to cold loads, other CPUs,
portable binaries, other models, or low-power energy consumption. The adapter
does not validate GGUF, Llama, quantization, batching, multilingual quality, or
production-serving behavior.

## Competitive benchmark follow-up

The measurements above are preserved as the original TinyStories baseline.
The later, repeated BDNA/PyTorch comparison uses an expanded benchmark harness,
records end-to-end fixed-decode timing, and retains per-run raw samples. See
[the competitive comparison](COMPETITIVE_COMPARISON.md) and its
[methodology](BENCHMARK_METHODOLOGY.md); do not substitute the older baseline
numbers for that separate campaign.

The December 1 baseline rerun, CTest result, operator profile, and rejected
GEMV experiments are summarized in [BASELINE_STATUS.md](BASELINE_STATUS.md),
with raw samples under
[`phase1_cpu_audit_20261201`](../../benchmarks/results/phase1_cpu_audit_20261201/).
