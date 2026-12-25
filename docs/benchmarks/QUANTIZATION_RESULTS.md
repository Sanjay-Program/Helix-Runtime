# Quantization results

## Pinned SmolLM-135M F32 versus BDNA row-wise Q8

The Q8 path is symmetric, per-output-channel weight-only quantization for the
exact pinned SmolLM checkpoint. Matrix weights and token embeddings are INT8;
per-row scales, RMSNorm weights, activations, and KV cache remain F32. Results
are native BDNA measurements on one shared Fedora host with one CPU thread.

| Metric | F32 | Q8 |
|---|---:|---:|
| Model weight bytes, including scales/norms | 538,060,032 | 135,439,104 |
| Total requested model bytes, including metadata/cache/scratch | 632,709,830 | 230,088,902 |
| Short-prompt process peak RSS | 530,680 KiB | 137,208 KiB |
| Load median | 273.089 ms | 197.617 ms |
| Four-token prefill median | 127.589 ms | 59.689 ms |
| Four cached decode steps median | 127.042 ms | 58.169 ms |

Across the four pinned prompts and 53 measured full-vocabulary logit vectors,
Q8 had maximum absolute error `11.769022`, mean absolute error `0.40602298`,
and top-1 agreement `48/53` against F32. Perplexity over in-prompt next-token
targets was `30.4823` for F32 and `32.7261` for Q8, a 7.36% increase. The Q8
greedy continuation matched the F32 reference for all 16 tested decode steps
before any divergence. All 12 tokenizer tests remain exact.

The Q8 quality gate in the pinned test requires at least 80% logit-vector
top-1 agreement and no more than a 10% perplexity increase. This small prompt
set is a smoke/quality check, not a held-out language-model evaluation or a
general quality guarantee. Q8 is reference-tested only for this exact
checkpoint.

Five sequential single-process benchmark samples per precision were taken
after a warm-up, alternating F32/Q8 order. Q8 weight storage is 74.8% smaller;
short-prompt process peak RSS is 74.1% lower. Decode time was 54.2% lower in
these samples. Full-context memory profiles showed process RSS of 627,344 KiB
for direct F32 and 233,228 KiB for Q8; these are isolated one-run profiles,
not paired throughput trials.

Raw quality and timing data:
[`smollm_f32_q8_benchmark.json`](../../benchmarks/results/phase3_memory/smollm_f32_q8_benchmark.json).
Per-run quality metrics:
[`smollm_q8_quality.json`](../../benchmarks/results/phase3_memory/smollm_q8_quality.json).
The reference checks run as `llama_smollm_q8_quality`; binary-format round trip
and reduced-memory-budget checks run as `llama_smollm_q8_format`.

## Other precision and runtime support

| Runtime / format | F32 | F16 / BF16 | INT8 | INT4 |
|---|---|---|---|---|
| BDNA TinyStories adapter | Reference-tested | Unsupported | Not implemented | Not implemented |
| BDNA SmolLM-135M | Reference-tested | Unsupported | Row-wise Q8 reference-tested | Not implemented |
| PyTorch CPU reference | F32 reference | Not tested | Not tested | Not tested |
| llama.cpp / ONNX Runtime GenAI | Not compared | Not compared | Not compared | Not compared |

INT4 is only a feasibility estimate. It is not implemented or validated;
see [INT4 feasibility](../architecture/PHASE3_INT4_FEASIBILITY.md). No
cross-runtime or TinyStories quantization comparison is claimed.
