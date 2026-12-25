# Model Compatibility

Statuses are evidence-based: `VERIFIED AGAINST REFERENCE`, `TESTED`,
`EXPERIMENTAL`, `MEASURED`, and `UNSUPPORTED`.

| Capability | Status | Exact scope / evidence |
|---|---|---|
| Existing custom BDM1 package | TESTED | F32 `bdna-tiny-decoder` synthetic lifecycle fixture; existing public load API preserved |
| External model format | TESTED | Safetensors subset: validated F32 tensors are loaded directly; no full-checkpoint BDM1 temporary copy |
| Model architecture | VERIFIED_AGAINST_REFERENCE | `tinystories-byte-gpt-v1`: width 128, 5 layers, 4 attention heads, 32 head dimensions, 512 MLP dimension, 256-byte context |
| Tokenizer | VERIFIED_AGAINST_REFERENCE | Published byte identity: UTF-8 byte `n` maps to token ID `n`, for IDs 0–255; tokenizer input/output parity checked |
| Tensor names and types | TESTED | Exactly 43 required F32 tensors with architecture-specific dimensions; extra/missing/wrong-sized tensors fail |
| Pretrained model | VERIFIED_AGAINST_REFERENCE | `holland202/tiny-stories-1m@c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; actual weights, not generated test weights |
| Numerical parity | VERIFIED_AGAINST_REFERENCE | Pinned PyTorch CPU reference; 5 prompts, 38 prefill/decode logit vectors, max absolute error `1.7166138e-5`, mean absolute error `2.0393485e-6`, exact greedy agreement |
| KV cache | VERIFIED_AGAINST_REFERENCE | Sequential decode compared at each tested step with full-prefix PyTorch inference; prompt/cache reset tested |
| Generation | TESTED | Native and Python greedy generation; sampled temperature/top-k/top-p and seeded determinism tested separately |
| Memory safety | TESTED, LIMITED | Truncated/malformed headers, unsupported dtype, bad offsets, overflowing shapes, missing weights, infinite weights/config, budget rejection, ASan/UBSan |
| CPU performance | MEASURED | Warmed repeated end-to-end loader/prefill/decode baseline; host/compiler/model details in `docs/benchmarks/RESULTS.md` |
| SmolLM CPU performance | MEASURED, DIRECTIONAL | Five sequential one-thread F32/Q8 samples: median load 273.1/197.6 ms, four-token prefill 127.6/59.7 ms, four cached decode steps 127.0/58.2 ms, prompt-process peak RSS 530,680/137,208 KiB |
| Q8 weight-only inference | VERIFIED AGAINST REFERENCE, LIMITED | Exact SmolLM-135M only; symmetric row-wise INT8 matrices, F32 scales/norms/activations/KV, 48/53 logit top-1 matches, 7.36% prompt perplexity increase, 16/16 tested greedy decode steps |
| BDQ8 serialization | TESTED | Versioned little-endian `BDQ8` v1, row-wise INT8 plus per-row F32 scales and F32 rank-1 norms; exact one-token inference round trip and malformed-header rejection |
| SIMD dispatch | EXPERIMENTAL FOR THIS MODEL | Build uses existing project flags; no separate model-kernel runtime dispatch or portable-vs-optimized benchmark |
| C API | TESTED | BDM1 and external model lifecycle, logits, byte tokenizer, cache, greedy generation |
| Python API | TESTED | `ctypes` wrapper exercised against the CMake-built shared library |
| GGUF | UNSUPPORTED | No GGUF header/metadata/tensor/tokenizer adapter |
| SmolLM 135M Llama architecture | VERIFIED AGAINST REFERENCE | Exact pinned F32 checkpoint, 272 tensors, tied embeddings, GQA (9 Q / 3 KV heads), split-half RoPE, RMSNorm, SwiGLU, reset, context-boundary checks, and opt-in Q8 reference quality |
| Hugging Face GPT-2 byte-level BPE tokenizer | VERIFIED AGAINST REFERENCE | Pinned SmolLM tokenizer JSON; native C/Python PCRE2-backed pretokenization, byte mapping, ranked merges, special-token IDs, and decode round-trip |
| Other Llama-family checkpoints | EXPERIMENTAL | Standard F32 Llama configurations may load; only the exact SmolLM checkpoint is parity-verified. RoPE scaling, attention/MLP biases, non-SiLU activations, and non-BPE tokenizer pipelines are rejected or unsupported |
| Qwen, Mistral, Gemma, Phi | UNSUPPORTED | No architecture-specific adapters or reference tests |
| Batch/continuous inference | UNSUPPORTED | No multi-sequence or shared/multi-user KV management |

## Tested model provenance

- Repository: [`holland202/tiny-stories-1m`](https://huggingface.co/holland202/tiny-stories-1m/tree/c98f8cbf60000d9127ae351370ecabf0d9b0e0e2).
- Exact revision: `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`.
- License stated by its pinned model card: weights `CDLA-Sharing-1.0`; code `MIT`. See the card and the [CDLA Sharing 1.0 terms](https://cdla.dev/sharing-1-0/).
- Architecture: byte-level, pre-LayerNorm GPT; 1,018,624 trained F32 parameters; context length 256 bytes; embeddings tied to output projection.
- Checkpoint SHA-256: `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`.
- Reference code SHA-256: `06bd9c06f6b2031cfb82e43ac680668ff1d81b21faed6c0d0f12aa66f5a0e440`.
- The card describes the run as self-tested/not independently reproduced. Inference parity does not independently validate its training run, data provenance, benchmark claims, or generated-text quality.
- Weights and reference source stay outside the Git repository; configure their locations explicitly.

The checkpoint repository supplies `gpt.py` but no architecture `config.json` or tokenizer JSON. BDNA's explicit adapter encodes only the exact pinned configuration. The parser does not claim general Safetensors or ecosystem compatibility.

## Verified Llama-family checkpoint

- Repository: [`HuggingFaceTB/SmolLM-135M`](https://huggingface.co/HuggingFaceTB/SmolLM-135M/tree/1d461723eec654e65efdc40cf49301c89c0c92f4).
- Exact revision: `1d461723eec654e65efdc40cf49301c89c0c92f4`; model card license: Apache-2.0.
- Architecture: `LlamaForCausalLM`; vocabulary 49,152; hidden width 576; 30 layers; 9 query heads and 3 KV heads; head dimension 64; intermediate width 1,536; context 2,048; RMSNorm epsilon `1e-5`; RoPE theta 10,000; tied input/output embeddings.
- Checkpoint SHA-256: `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093`. The F32 Safetensors file is 538,090,408 bytes; the tied output matrix is omitted from the checkpoint and resolved to the input embedding.
- The architecture config sets a 1 GiB upper bound for weights, KV cache, and model scratch. KV storage at the full 2,048-token context is approximately 90 MiB (F32).
- Reference weights/tokenizer are external; configure `BDNA_LLAMA_MODEL`, `BDNA_LLAMA_CONFIG`, and `BDNA_LLAMA_REFERENCE_DIR` together. The tokenizer adapter requires PCRE2 8-bit development files.
- The Transformers reference is F32 because the pinned repository config otherwise selects BF16, while the actual Safetensors checkpoint contains F32 values. Native Q8 is independently compared against this same F32 reference.

The verified scope is one checkpoint and its tokenizer. The native tokenizer loader deliberately accepts the supported Hugging Face BPE + Digits + ByteLevel pipeline rather than claiming arbitrary `tokenizer.json` compatibility.

The pinned native-vs-Transformers CPU test covers 12 tokenizer inputs (including digit runs, contractions, whitespace, Tamil, emoji, other Unicode scripts, and special tokens), exact decode round trips, four prefill prompts, and four cached greedy decode steps per prompt. It checks 53 full-vocabulary logit vectors: max absolute error `1.0299683e-4`, mean absolute error `6.5944559e-6`, and top-1 agreement `53/53`. The logit gate is `2e-4`; token IDs and greedy next-token choices must match exactly.

The latest F32/Q8 benchmark uses one warm-up per precision and five sequential
independent processes per precision, alternating order, one thread, prompt
`Hello, world!` (four tokens), and four decode steps. Median F32/Q8 model load
was 273.1/197.6 ms; prefill 127.6/59.7 ms; four cached decode steps
127.0/58.2 ms; and prompt-process peak RSS 530,680/137,208 KiB. The historical
Phase 2 result was 503 ms load / 120.5 ms prefill / 121.3 ms decode /
622,200 KiB peak; reset semantics changed to avoid clearing the full cache, so
peak RSS is not directly comparable. Measurements are directional on a shared
host, not TinyStories comparisons or general throughput claims. See
[`smollm_f32_q8_benchmark.json`](../../benchmarks/results/phase3_memory/smollm_f32_q8_benchmark.json)
and [quantization results](../benchmarks/QUANTIZATION_RESULTS.md).
