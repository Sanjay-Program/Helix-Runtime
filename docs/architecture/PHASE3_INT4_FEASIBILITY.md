# Phase 3 INT4 Feasibility

## Assessment

INT4 is feasible as a future memory optimization, but it is not implemented or
quality-validated. The current row-wise Q8 path already runs the pinned
SmolLM-135M model with a measured full-context process RSS of 233,228 KiB on
the 8 GB target system. F32 also fits comfortably in RAM in this test, so INT4
is not currently required to run this checkpoint.

## Size estimate only

The pinned F32 checkpoint has 134,479,872 two-dimensional matrix elements.
Keeping the current row-wise F32 scales and F32 norms, packing two signed
4-bit values per byte would require approximately:

| Component | Estimated bytes |
|---|---:|
| Packed INT4 matrix values | 67,239,936 |
| Existing F32 per-row scales | 818,688 |
| F32 RMSNorm vectors | 140,544 |
| Estimated total weight storage | 68,199,168 |

This is about 65.0 MiB, versus the measured Q8 weight storage of 135,439,104
bytes (129.1 MiB). Adding the existing F32 KV cache and scratch gives an
estimated 162,805,760 requested bytes before model metadata, compared with
230,045,696 requested bytes for Q8 before metadata. These are storage
arithmetic only; no INT4 runtime, RSS, or speed was measured.

## Why existing Q4 code is not an implementation

[`src/quant/quantize.c`](../../src/quant/quantize.c) contains general block
Q4_0/Q4_1 helpers, but those routines use fixed 32-element blocks and process
`n / 32` blocks, dropping tails. They allocate through the tensor workspace
and are not integrated with the transformer model loader or inference GEMV.
They do not define the row-scale representation, odd-column packing, model
serialization, or activation/weight multiply semantics needed by the adapter.

## Recommendation and acceptance gates

Defer INT4 until a measured use case needs materially less than the Q8
full-context footprint. A future implementation should define one format
before coding, include odd-size and tail-safe packing tests, validate
serialization corruption and scale bounds, and run sequential F32/Q8/INT4
reference comparisons on representative prompts. Require explicit perplexity,
greedy-sequence, memory, load-time, and decode-throughput gates before
advertising support. The current Q8 result is not evidence that INT4 quality
will be acceptable.
