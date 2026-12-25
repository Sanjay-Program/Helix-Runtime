# Inference pipeline

Source: `src/model/model.c`, `include/bdna_model.h`.

## End-to-end flow

```mermaid
flowchart TD
    TEXT["Prompt text"] --> TOK["Tokenizer encode\nbyte identity or HF ByteLevel BPE"]
    TOK --> IDS["token IDs"]
    IDS --> LOAD["Model already loaded\nweights + config + KV cache"]
    LOAD --> PREFILL["bdna_model_prefill or bdna_context_prefill"]
    PREFILL --> FWD1["For each prompt token:\nforward_one_token + cache append"]
    FWD1 --> LOGITS1["Current logits"]
    LOGITS1 --> SAMPLE1["Sampling: greedy / temperature / top-k / top-p"]
    SAMPLE1 --> DEC["bdna_model_decode or bdna_context_decode\n(loop)"]
    DEC --> FWD2["forward_one_token(input token)\nappend K/V at position"]
    FWD2 --> SAMPLE2["Sample next token"]
    SAMPLE2 --> DEC
    SAMPLE2 --> DETOK["Tokenizer decode"]
    DETOK --> OUT["Output text"]
```

## Transformer operation order

The verified adapters execute transformer blocks directly in
`src/model/model.c`.

### TinyStories byte-GPT (`tinystories-byte-gpt-v1`)

- Width 128, 5 layers, 4 heads, head dimension 32, MLP 512, context 256,
  vocabulary 256.
- Pre-LayerNorm block: LayerNorm → QKV projection → causal attention →
  LayerNorm → MLP with GELU → residual updates.
- Tied input embedding and output projection.
- Byte identity tokenizer: UTF-8 byte `n` maps to token ID `n` for 0–255.

### SmolLM-135M Llama (`llama-hf-f32-v1`)

- Vocabulary 49,152, hidden 576, 30 layers, 9 query heads / 3 KV heads
  (GQA), head dimension 64, intermediate 1,536, context 2,048, RMSNorm epsilon
  `1e-5`, RoPE theta 10,000, tied embeddings.
- RMSNorm → Q/K/V projections → split-half RoPE → causal GQA attention with
  KV cache → RMSNorm → SwiGLU MLP → residual updates.
- Optional Q8 weight-only path for matrix weights; norms, activations, scales,
  and KV cache remain F32.

## KV-cache behaviour

- Each model handle owns one F32 KV cache sized for the configured context.
- `bdna_model_reset` invalidates the logical position and logits; it does not
  zero the full KV allocation.
- Prefill appends one token at a time. Decode appends one token and computes
  logits from the cached history.
- `bdna_model_prefill` fails if the prompt would exceed the context length.
- `bdna_context_*` APIs allocate separate context state (KV, scratch, logits,
  RNG) with a per-context context config and memory limit. They share the
  immutable model weights. Do not use one context from multiple threads at the
  same time without external synchronization.

## Sampling

`bdna_generation_config_t`:

```c
typedef struct {
    float temperature;      /* 0 = greedy */
    int top_k;              /* 0 = disabled */
    float top_p;            /* 1.0 = disabled */
    int max_new_tokens;
    unsigned int seed;
} bdna_generation_config_t;
```

Greedy output is what the reference parity tests compare. Temperature/top-k/
top-p sampling and seeded determinism are tested separately; RNG streams are
not expected to match another runtime.

## Correctness gates

- TinyStories: 5 prompts, 38 logit vectors, 9,728 F32 values. Test gate:
  absolute error ≤ `1e-4`: max observed `1.7166138e-5`, greedy 38/38.
- SmolLM F32: 12 tokenizer fixtures, 4 prompts, 4 cached greedy steps, 53
  logit vectors. Test gate: absolute error ≤ `2e-4`: max observed
  `1.0299683e-4`, top-1 53/53.
- SmolLM Q8: quality test runs the same reference comparison and allows the
  documented Q8 tolerance; see [quantization](quantization.md).

## Performance shape (measured, not guaranteed)

- Prefill is serial token-by-token and repeats GEMV work per prompt token.
- Cached decode is the strongest measured path on the small TinyStories
  checkpoint.
- Model inference is single-threaded.
- Callgrind attributed 47.3% of simulated inference instructions to the
  model-local `gemv` (instruction count, not wall-time share).

See [Bottleneck analysis](../benchmarks/BOTTLENECK_ANALYSIS.md) and
[Phase 4 report](../benchmarks/phase4_report.md).
