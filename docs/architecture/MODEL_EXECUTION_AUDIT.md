# Model Execution Audit

Audit updated 2026-12-01 after Phase 3 reference validation.

## Verified execution paths

| Component | Status | Evidence / limits |
|---|---|---|
| BDM1 model/config API | TESTED | F32 configuration and package lifecycle regression test; existing `bdna_native_model_load` API remains unchanged |
| TinyStories external weights | VERIFIED AGAINST REFERENCE | Actual F32 Safetensors weights at revision `c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; all 43 expected named tensors and shapes are required |
| Safetensors container subset | TESTED | Header, shape, dtype, contiguous offsets, file bounds, dimension multiplication, tensor count, and finite F32 values are checked before model creation |
| Architecture | VERIFIED AGAINST REFERENCE | Five pre-LayerNorm blocks, width 128, four attention heads, head width 32, interleaved RoPE, GELU MLP, residual connections, final LayerNorm, tied embedding/output matrix |
| Tokenizer | VERIFIED AGAINST REFERENCE | The model maps each UTF-8 byte directly to token IDs 0–255; decoding returns the original bytes |
| Prefill and logits | VERIFIED AGAINST REFERENCE | Fixed prompts compare the final prompt-token logits against the pinned PyTorch implementation |
| KV cache | VERIFIED AGAINST REFERENCE | Up to eight sequential single-token decode steps per prompt compared against full-prefix PyTorch recomputation; the 255-byte boundary case runs one cache step |
| Greedy generation | TESTED | Native Python and C API generation, deterministic output, and per-step greedy token agreement with the reference |
| Sampling | TESTED, LIMITED | Temperature, top-k, and top-p sampling are implemented; seeded reproducibility and invalid temperature/top-p are regression-tested, but sampled token streams are not compared across RNG implementations |
| Memory limits | TESTED, LIMITED | The adapter validates F32 tensor/model working-set sizes against `memory_limit_bytes`; 32 MiB TinyStories limit and insufficient file budget are tested |
| C/Python lifecycle | TESTED | C API model/tokenizer/context use and Python `ctypes` model load, logits, generation, reset, and byte decoding |
| GGUF / other model formats | UNSUPPORTED | No GGUF parser or adapter is implemented |
| Quantized pretrained models | UNSUPPORTED | The existing tensor quantization tests do not establish quantized LLM weight loading or execution |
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
3. Convert the supported checkpoint subset into the existing BDM1 reader through a temporary file; the model owns loaded tensor/cache/scratch allocations afterward.
4. Encode the UTF-8 prompt as its original byte IDs; no normalization or special-token insertion occurs.
5. Prefill executes each prompt byte and writes each layer's K/V entries.
6. Decode executes one byte at the tracked position using the retained KV cache and returns next-token logits.
7. Reset clears positions and cache contents before an unrelated prompt; destroy releases model-owned storage.

The conversion currently performs extra file I/O and memory copies; zero-copy/mmap loading is not claimed.

## Reference comparison

The independent test imports the pinned model's published `gpt.py`, loads the real checkpoint with `safetensors`, and compares BDNA's logits against PyTorch CPU inference. It checks five prompts: short English, multi-byte English, punctuation, Tamil plus emoji, and a 255-byte context-boundary input. For each prompt it verifies byte token IDs, prefill logits, autoregressive greedy token IDs, and successive cached decode logits against full-prefix reference recomputation.

Across 38 logit vectors / 9,728 values: maximum absolute error `1.7166138e-5`, mean absolute error `2.0393485e-6`, maximum relative error `5.9465378e-4` for reference elements with magnitude above `1e-6`, and cosine similarity `0.999999999999929`; top-1 agreement was `38/38`, top-five-set agreement `190/190`, and greedy token agreement `38/38`. The regression gate is absolute error `<=1e-4` for every compared vector and exact greedy-token agreement. There are `8739` elementwise-unequal F32 results; their differences remain within the measured absolute tolerance and are consistent with floating-point accumulation/kernel-order differences.

## Known limitations

- Only CPU F32 execution of this single fixed byte-GPT configuration is verified.
- Safetensors F16/BF16/integer/quantized types, sharded files, arbitrary architectures, and general tokenizer assets are rejected or unsupported.
- The legacy external-loader API still returns `NULL`; `bdna_native_model_load_safetensors_ex` additionally returns a status and optional caller-owned diagnostic buffer. Parser diagnostics classify I/O, memory-budget, shape, dtype, and corrupt-file failures; failures inside the final converted-model validation remain grouped as corrupt/validation failures.
- Generation has no streaming interface, repetition penalty, continuous batching, or configurable worker-thread count.
- Reset currently clears the allocated KV arrays; contexts are mutable and not safe for concurrent calls on the same model.
- The project-wide `-march=native` build flag means portability of the complete library binary to CPUs lacking this host's instruction set was not verified.
- TinyStories is English story-oriented. Byte-tokenizer parity on Tamil/emoji is a tokenizer property, not evidence of multilingual language quality.
