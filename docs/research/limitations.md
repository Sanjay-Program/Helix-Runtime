# Limitations

This is the short list of what BDNA does not do. The detailed evidence table
is in [BDNA_CURRENT_STATE_AUDIT.md](../BDNA_CURRENT_STATE_AUDIT.md).

## Model support

- Only two exact pretrained checkpoints are reference-verified:
  `holland202/tiny-stories-1m` and `HuggingFaceTB/SmolLM-135M`.
- "Llama-family" support is not general. RoPE scaling, attention/MLP biases,
  non-SiLU activations, quantized KV, and other tokenizer pipelines are
  rejected or unsupported.
- Qwen, Mistral, Gemma, Phi, GGUF, sharded checkpoints, and arbitrary
  Safetensors files are not supported.
- ONNX parsing exists, but ONNX execution is not verified.
- The generic `src/nlp/tokenizer.c` is a demonstration, not the verified
  tokenizer path.

## Execution

- Model inference is single-threaded. The thread pool exists for the general
  library but is not used by model execution.
- Prefill is serial, one token at a time.
- Model state (KV cache, scratch, logits, RNG) is mutable. The explicit
  context API allocates per-context state, but no concurrency stress test
  exists. Do not share one model or context concurrently without external
  synchronization.
- No batched causal prefill, continuous batching, request scheduling, prefix
  caching, streaming API, or serving layer.
- No GPU, CUDA, Metal, or distributed execution. Header enum stubs and CMake
  options for CUDA/Metal do not implement a backend.

## Quantization

- Q8 is symmetric row-wise weight-only INT8 for the SmolLM adapter only.
- Norms, activations, and KV cache stay F32.
- Q8 quality is a small smoke evaluation (4 prompts, 53 vectors).
- INT4 model support is not implemented.

## Memory

- `memory_limit_bytes` bounds model-owned weights, metadata, KV cache, and
  conservative scratch. It is not a process RSS limit.
- Weights are copied into model-owned allocations. mmap-backed weights are not
  implemented.
- Tokenizer memory is outside the model memory budget and stats.
- Full-context SmolLM F32 KV cache is about 90 MiB.

## Portability and numerics

- Global `-ffast-math` can change floating-point results.
- Non-AVX2 x86 and ARM NEON fallback were not tested end-to-end.
- macOS and Windows are not tested.
- The Makefile build applies `-march=native` globally; CMake isolates AVX2
  translation units, but both builds still use GNU/Clang-style flags.
- Debug/ASan CTest historically had failures (leaks, GBDT out-of-bounds read,
  Python ASan preload). On the audit host, sanitizer runtimes were unavailable.

## Security and reliability

- No fuzz campaign, allocation-failure injection, or sustained parser testing.
- Graph loaders and generic tensor shape arithmetic need more validation.
- Python struct layouts are manually synchronized with C; no ABI negotiation.
- No network server exists, so there is no authentication, quota, or
  multi-tenancy boundary to assess.

## Documentation

- Some historical documents (`HELIX_*`, old `docs/ARCHITECTURE.md` text)
  describe unimplemented phases and stubs. Use the current audit and inventory
  for status.
- The GitHub repository name (`Helix-Runtime`) differs from the project name
  BDNA.
- Version metadata says `2.0.0` while the prepared release identifier is
  `0.1.0-experimental`.
