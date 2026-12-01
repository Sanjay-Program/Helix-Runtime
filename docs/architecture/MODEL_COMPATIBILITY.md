# Model Compatibility

Statuses are evidence-based: `VERIFIED_AGAINST_REFERENCE`, `TESTED`,
`EXPERIMENTAL`, and `UNSUPPORTED`.

| Capability | Status | Exact scope / evidence |
|---|---|---|
| Existing custom BDM1 package | TESTED | F32 `bdna-tiny-decoder` synthetic lifecycle fixture; existing public load API preserved |
| External model format | TESTED | Safetensors container subset: F32 tensors only, validated through the native BDM1 reader |
| Model architecture | VERIFIED_AGAINST_REFERENCE | `tinystories-byte-gpt-v1`: width 128, 5 layers, 4 attention heads, 32 head dimensions, 512 MLP dimension, 256-byte context |
| Tokenizer | VERIFIED_AGAINST_REFERENCE | Published byte identity: UTF-8 byte `n` maps to token ID `n`, for IDs 0–255; tokenizer input/output parity checked |
| Tensor names and types | TESTED | Exactly 43 required F32 tensors with architecture-specific dimensions; extra/missing/wrong-sized tensors fail |
| Pretrained model | VERIFIED_AGAINST_REFERENCE | `holland202/tiny-stories-1m@c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`; actual weights, not generated test weights |
| Numerical parity | VERIFIED_AGAINST_REFERENCE | Pinned PyTorch CPU reference; 5 prompts, 38 prefill/decode logit vectors, max absolute error `1.7166138e-5`, mean absolute error `2.0393485e-6`, exact greedy agreement |
| KV cache | VERIFIED_AGAINST_REFERENCE | Sequential decode compared at each tested step with full-prefix PyTorch inference; prompt/cache reset tested |
| Generation | TESTED | Native and Python greedy generation; sampled temperature/top-k/top-p and seeded determinism tested separately |
| Memory safety | TESTED, LIMITED | Truncated/malformed headers, unsupported dtype, bad offsets, overflowing shapes, missing weights, infinite weights/config, budget rejection, ASan/UBSan |
| CPU performance | MEASURED | Warmed repeated end-to-end loader/prefill/decode baseline; host/compiler/model details in `docs/benchmarks/RESULTS.md` |
| Quantization | UNSUPPORTED FOR THIS MODEL | No pretrained Q4/Q8 loader or quality/performance comparison |
| SIMD dispatch | EXPERIMENTAL FOR THIS MODEL | Build uses existing project flags; no separate model-kernel runtime dispatch or portable-vs-optimized benchmark |
| C API | TESTED | BDM1 and external model lifecycle, logits, byte tokenizer, cache, greedy generation |
| Python API | TESTED | `ctypes` wrapper exercised against the CMake-built shared library |
| GGUF | UNSUPPORTED | No GGUF header/metadata/tensor/tokenizer adapter |
| Llama, Qwen, Mistral, Gemma, Phi, GPT-2 BPE | UNSUPPORTED | No compatible weight/tokenizer adapter or reference test |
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
