# Model Execution Audit

Audit updated 2026-12-01 after Phase 2 SmolLM reference validation.

## Verified execution paths

| Component | Status | Evidence / limits |
|---|---|---|
| BDM1 model/config API | TESTED | F32 configuration and package lifecycle regression test; existing `bdna_native_model_load` API remains unchanged |
| TinyStories external weights | VERIFIED AGAINST REFERENCE | Actual F32 Safetensors weights at revision `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; all 43 expected named tensors and shapes are required |
| Safetensors container subset | TESTED | Header, shape, dtype, contiguous offsets, file bounds, dimension multiplication, tensor count, and finite F32 values are checked; tensors load directly without a checkpoint-sized temporary BDM1 file |
| Architecture | VERIFIED AGAINST REFERENCE | Five pre-LayerNorm blocks, width 128, four attention heads, head width 32, interleaved RoPE, GELU MLP, residual connections, final LayerNorm, tied embedding/output matrix |
| Tokenizer | VERIFIED AGAINST REFERENCE | The model maps each UTF-8 byte directly to token IDs 0–255; decoding returns the original bytes |
| Prefill and logits | VERIFIED AGAINST REFERENCE | Fixed prompts compare the final prompt-token logits against the pinned PyTorch implementation |
| KV cache | VERIFIED AGAINST REFERENCE | Up to eight sequential single-token decode steps per prompt compared against full-prefix PyTorch recomputation; the 255-byte boundary case runs one cache step |
| Greedy generation | TESTED | Native Python and C API generation, deterministic output, and per-step greedy token agreement with the reference |
| Sampling | TESTED, LIMITED | Temperature, top-k, and top-p sampling are implemented; seeded reproducibility and invalid temperature/top-p are regression-tested, but sampled token streams are not compared across RNG implementations |
| Memory limits | TESTED, LIMITED | F32 and Q8 loaders validate weight storage, KV cache, and conservative scratch against `memory_limit_bytes`; Q8 passes a 256 MiB budget that rejects F32 for SmolLM |
| C/Python lifecycle | TESTED | C API model/tokenizer/context use and Python `ctypes` model load, logits, generation, reset, and byte decoding |
| SmolLM 135M Llama execution | VERIFIED AGAINST REFERENCE | Exact pinned F32 Safetensors checkpoint; 30-layer GQA/SwiGLU model, tied embeddings, reset/replay equality, and context overflow rejection |
| Hugging Face BPE tokenizer | VERIFIED AGAINST REFERENCE | Pinned tokenizer JSON; 12 C/Python API token-ID comparisons and byte-exact decode round trips, including Unicode, digits, whitespace, contractions, and special tokens |
| SmolLM F32/Q8 performance | MEASURED, DIRECTIONAL | Five sequential one-thread samples; F32/Q8 median load 273.1/197.6 ms, four-token prefill 127.6/59.7 ms, four cached decode steps 127.0/58.2 ms, prompt-process peak RSS 530,680/137,208 KiB |
| GGUF / other model formats | UNSUPPORTED | No GGUF parser or adapter is implemented |
| SmolLM Q8 execution | VERIFIED AGAINST REFERENCE, LIMITED | Opt-in symmetric per-output-row INT8 matrices, F32 row scales/norms/activations/KV, BDQ8 v1 round-trip; only the pinned SmolLM checkpoint has quality evidence |
| INT4 / other quantized models | UNSUPPORTED | No INT4 model loading/execution or Q8 support for TinyStories/other Llama checkpoints |
| Batch/continuous serving | UNSUPPORTED | One mutable context per model; no continuous batching, streaming, or multi-user cache |

## Exact TinyStories adapter

Source model: [`holland202/tiny-stories-1m`](https://huggingface.co/holland202/tiny-stories-1m/tree/c98f8cbf60000d9127ae351370ecabf0d9b0e0e2), revision `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`.

- Checkpoint: `model.safetensors`, SHA-256 `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`.
- Architecture reference: pinned `gpt.py`, SHA-256 `06bd9c06f6b2031cfb82e43ac680668ff1d81b21faed6c0d0f12aa66f5a0e440`.
- 1,018,624 trained F32 parameters; 256 byte tokens; five 128-wide, four-head blocks; 512-wide MLP; 256-byte context; tied embeddings.
- The model card associates the weights with the TinyStories dataset's CDLA-Sharing-1.0 license and the model code with MIT. Review the [pinned card](https://huggingface.co/holland202/tiny-stories-1m/tree/c98f8cbf60000d9127ae351370ecabf0d9b0e0e2) and [license terms](https://cdla.dev/sharing-1-0/) before redistribution.
- The card explicitly says its training/evaluation run was self-tested and not independently reproduced. BDNA's parity result verifies inference implementation, not the card's training or quality claims.

The model has no `config.json` or tokenizer JSON in the published files. The explicit `bdna_model_config_tinystories_byte_gpt` adapter encodes the pinned architecture metadata; it is not a general metadata-driven architecture mapper.

## Loading and inference

1. Select the explicit TinyStories adapter configuration; essential values are not defaulted.
2. Read Safetensors header and require the complete 43-tensor name/shape set, F32 dtypes, non-overlapping in-range tensor offsets, and bounded size calculations.
3. Validate tensor metadata, then read each Safetensors tensor directly into its model-owned F32 buffer; the opt-in Q8 path reads one matrix row at a time and stores quantized bytes and scales.
4. Encode the UTF-8 prompt as its original byte IDs; no normalization or special-token insertion occurs.
5. Prefill executes each prompt byte and writes each layer's K/V entries.
6. Decode executes one byte at the tracked position using the retained KV cache and returns next-token logits.
7. Reset invalidates positions/logits without clearing the full K/V allocation; every entry is overwritten before it can be read by a new prefill. Destroy releases model-owned storage.

The loader removes full-checkpoint temporary-file conversion but still copies
F32 tensor data once into model-owned buffers. Zero-copy/mmap loading is not
claimed.

## SmolLM Llama adapter

The optional Llama path supports Hugging Face Llama-format F32 Safetensors. It maps the checkpoint's embedding, norm, attention, and MLP names to the existing native tensors, validates their shapes, and uses the embedding as the output projection when tied weights omit `lm_head.weight`. Inference uses RMSNorm, grouped-query attention, split-half RoPE, SwiGLU, residuals, and an F32 KV cache.

The first reference-verified checkpoint is [`HuggingFaceTB/SmolLM-135M`](https://huggingface.co/HuggingFaceTB/SmolLM-135M/tree/1d461723eec654e65efdc40cf49301c89c0c92f4), pinned at `1d461723eec654e65efdc40cf49301c89c0c92f4` (Apache-2.0). It has a 49,152-token vocabulary, hidden width 576, 30 layers, 9 Q / 3 KV heads, head dimension 64, 1,536-wide MLP, and 2,048-token context. Its F32 checkpoint is 538,090,408 bytes (SHA-256 `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093`); the config imposes a 1 GiB working-set budget. At full context, the F32 KV cache is approximately 90 MiB.

The native tokenizer reads the Hugging Face `tokenizer.json` directly. Its supported pipeline is ByteLevel BPE with individual-digit pretokenization; PCRE2 provides the Unicode-aware GPT-2 pretokenization expression. It handles byte-to-Unicode mapping, merge ranks, added special tokens, and UTF-8 decode. Other tokenizer pipelines and unsupported Llama features (RoPE scaling, attention/MLP biases, and non-SiLU activations) are rejected; only the pinned SmolLM checkpoint has reference parity evidence.

The test uses the pinned tokenizer and Transformers model with F32 weights. It checks 12 tokenizer cases and exact round trips, then four prompts covering 53 prefill/decode logit vectors against full-prefix CPU inference. Maximum absolute logit error is `1.0299683e-4`, mean absolute error `6.5944559e-6`, and top-1 agreement is `53/53`; token IDs and greedy next-token choices must agree. The reference gate is `2e-4`.

Five sequential single-process benchmark samples per precision were captured
after a warm-up, alternating F32/Q8 order, one thread, the four-token prompt
`Hello, world!`, and four decode steps. Median F32/Q8 load was 273.1/197.6 ms,
prefill 127.6/59.7 ms, cached decode 127.0/58.2 ms, and prompt-process peak
RSS 530,680/137,208 KiB. These are directional measurements on a shared
machine; the Phase 2 comparison used a different reset implementation. See
the [raw samples](../../benchmarks/results/phase3_memory/smollm_f32_q8_benchmark.json).

## Q8 weight-only path

The Q8 loader quantizes every two-dimensional matrix row to signed INT8 with
one F32 scale per output row; all one-dimensional norms stay F32. Activations
and K/V cache remain F32. `BDQ8` v1 persists this representation and is tested
for one-token exact inference round-trip and malformed-header rejection.

The pinned F32 Transformers reference was compared with Q8 for four prompts
and 53 full-vocabulary logit vectors. Q8 logit top-1 agreement was 48/53,
maximum/mean absolute error was 11.769022/0.40602298, prompt-level perplexity
increased 7.36%, and tested greedy continuation matched for 16/16 decode
steps. This is limited quality evidence, not general quantized-model
compatibility. See [quantization design](./PHASE3_QUANTIZATION.md),
[results](../benchmarks/QUANTIZATION_RESULTS.md), and
[INT4 feasibility](./PHASE3_INT4_FEASIBILITY.md).

## Reference comparison

The independent test imports the pinned model's published `gpt.py`, loads the real checkpoint with `safetensors`, and compares BDNA's logits against PyTorch CPU inference. It checks five prompts: short English, multi-byte English, punctuation, Tamil plus emoji, and a 255-byte context-boundary input. For each prompt it verifies byte token IDs, prefill logits, autoregressive greedy token IDs, and successive cached decode logits against full-prefix reference recomputation.

Across 38 logit vectors / 9,728 values: maximum absolute error `1.7166138e-5`, mean absolute error `2.0393485e-6`, maximum relative error `5.9465378e-4` for reference elements with magnitude above `1e-6`, and cosine similarity `0.999999999999929`; top-1 agreement was `38/38`, top-five-set agreement `190/190`, and greedy token agreement `38/38`. The regression gate is absolute error `<=1e-4` for every compared vector and exact greedy-token agreement. There are `8739` elementwise-unequal F32 results; their differences remain within the measured absolute tolerance and are consistent with floating-point accumulation/kernel-order differences.

## Known limitations

- CPU F32 execution is reference-verified for the exact TinyStories and SmolLM checkpoints above; no other model checkpoint has equivalent parity evidence.
- Safetensors F16/BF16/integer/quantized types, sharded files, arbitrary architectures, and general tokenizer assets are rejected or unsupported.
- The legacy external-loader API still returns `NULL`; `bdna_native_model_load_safetensors_ex` additionally returns a status and optional caller-owned diagnostic buffer. Parser diagnostics classify I/O, memory-budget, shape, dtype, and corrupt-file failures; failures inside the final converted-model validation remain grouped as corrupt/validation failures.
- Generation has no streaming interface, repetition penalty, continuous batching, or configurable worker-thread count.
- Reset invalidates the logical cache length and logits without clearing the
  allocated KV arrays; contexts are mutable and not safe for concurrent calls
  on the same model.
- Phase 4 removed project-wide `-march=native` and isolated AVX2/FMA
  compilation. Runtime fallback on a non-AVX2 machine and non-x86 model
  execution remain unverified.
- SmolLM config/parser support does not establish parity for every Llama-family model; architecture options outside the tested path remain unsupported.
- TinyStories is English story-oriented. Tokenizer parity on Tamil/emoji is a tokenizer property, not evidence of multilingual language quality.
