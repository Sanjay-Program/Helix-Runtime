# Quantization

## Existing Q8 path

The existing opt-in Q8 path is symmetric, per-output-row weight-only INT8 for
the exact pinned SmolLM-135M adapter. Matrix weights and embeddings are
quantized; row scales, norms, activations, and KV cache remain F32. Quantized
dot products accumulate in F32. The F32 path remains the default.

BDQ8 version 1 remains the serialized format. It is little-endian, stores
signed INT8 row data and F32 scales, retains rank-1 F32 tensors, and rejects
malformed dimensions, scales, truncation, duplicate tensor names, and trailing
bytes. Phase 3's exact one-token round-trip and malformed-header tests remain
the compatibility baseline.

## Quality and resource evidence

For four prompts and 53 logit vectors, previous measured Q8 results were
48/53 top-1 matches, maximum/mean absolute error 11.769022/0.40602298, prompt
perplexity 32.7261 versus 30.4823 F32 (+7.36%), and 16/16 matching greedy
continuation steps. All 12 tokenizer fixtures matched. This is a limited smoke
evaluation, not a broad held-out quality result.

On the previous one-thread workload, Q8 model weight storage was
135,439,104 bytes versus 538,060,032 F32 bytes (74.8% less). Previous timing
medians and raw inputs are documented in
[Phase 3 quantization results](../benchmarks/QUANTIZATION_RESULTS.md).

## Phase 4 status

The format, quality baseline, and opt-in behavior are unchanged. Q8 model
GEMV now uses a runtime-gated AVX2 path with scalar fallback, and the pinned
reference/Q8 quality tests still pass. The Phase 4 benchmark shows the overall
generic-baseline build is slower than the prior `-march=native` run; the Q8
kernel change is not presented as an aggregate speedup. Full-context memory
and timing results are recorded in the
[Phase 4 benchmark report](../benchmarks/phase4_report.md). INT4 remains
unimplemented and is not inferred from generic tensor quantization helpers.
