# Development Roadmap

The current verified implementation map, dependency-aware architecture
sequence, and target design are maintained in the
[architecture audit](../architecture/CURRENT_ARCHITECTURE_AUDIT.md),
[architecture roadmap](../architecture/ROADMAP.md), and
[target architecture](../architecture/TARGET_ARCHITECTURE.md).

## Phase 3: pretrained model and numerical parity — completed for one model

- Added a strict, external Safetensors F32 adapter without changing the existing
  BDM1 public load API.
- Added the explicit `tinystories-byte-gpt-v1` configuration/architecture and
  identity byte tokenizer.
- Loaded the actual `holland202/tiny-stories-1m` weights and compared its
  prompt and successive cached decode logits against the pinned PyTorch
  implementation.
- Added loader malformed-file, model API, Python binding, generation, cache,
  sanitizer, and repeated end-to-end benchmark coverage.
- See the [execution audit](../architecture/MODEL_EXECUTION_AUDIT.md), exact
  [compatibility matrix](../architecture/MODEL_COMPATIBILITY.md), and
  [measured results](../benchmarks/RESULTS.md).
- This milestone verifies only this one tiny F32 architecture. It does not
  establish general LLM, GGUF, quantized, multilingual, multi-user, or
  production-serving capability.

## Completed: Phase 0 audit

- Inspected repository layout, public headers, build systems, source modules, tests, benchmarks, Python bindings, and documentation.
- Added [IMPLEMENTATION_INVENTORY.md](../architecture/IMPLEMENTATION_INVENTORY.md).
- Recorded [BASELINE.md](../benchmarks/BASELINE.md).
- Corrected TGN, ternary packing, CMake thread discovery, and benchmark fixture portability blockers.

## Next dependency-aware sequence

1. Fix the existing Debug-suite findings: GBDT child-index bounds, thread-local workspace cleanup, and test graph cleanup; configure ASan/Python integration correctly.
2. Broaden Safetensors malformed-file/fuzz coverage and allocation-failure testing.
3. Select a second clearly licensed model with a materially different architecture or tokenizer.
4. Implement only its required format, tensor types, and operators, then verify it against an independent reference before advertising support.
5. Preserve the TinyStories F32 path as a numerical oracle while measuring any portable/SIMD, threading, or quantized optimization.
6. Improve multi-context and serving behavior only after the single-context lifecycle and memory limits are robustly tested.
7. Continue the separate core-runtime work on tensor overflow validation, graph save/load safety, and thread-pool lifecycle.

## Phase 2 status

- Revalidated CMake and Make baselines.
- Added native `bdna-tiny-decoder` configuration, BDM1 F32 weight loading, tokenizer lifecycle, KV cache, and generation.
- Added `tests/test_model.c` covering package loading, Unicode-safe tokenization, prefill, decode, and generation.
- Phase 3 has since added one externally loaded model and reference-tested Python API; other architectures, quantized model execution, batch decode, and streaming remain unsupported.

## Next milestone

The extended Safetensors API now returns status codes and optional diagnostics.
Next, broaden malformed-file fuzz coverage and allocation-failure testing,
then verify one clearly licensed model with attention and tokenizer behavior
materially different from TinyStories. Keep the current F32 path as the
numerical regression oracle before considering quantization or threading.
