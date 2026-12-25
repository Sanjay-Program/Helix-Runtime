# CPU Backends

## Runtime and build selection

The shared tensor/NN API selects scalar, AVX2, or NEON kernels through
`src/simd/simd_dispatch.c` and `bdna_detect_simd`. Generic code is compiled for
the compiler's baseline target. On x86 GNU/Clang builds, AVX2/FMA translation
units are isolated with per-source flags; the generated elementwise kernels
also have scalar implementations when AVX2 is not compiled in.

The x86 detector checks CPUID AVX and OSXSAVE bits and verifies XCR0 YMM state
before reporting AVX, AVX2, or FMA. AVX-512 flags additionally require the
OS-managed opmask and ZMM state. AMX is not reported because its OS permission
and tile-state requirements are not checked.

## Model kernels

`src/model/model.c` has target-attributed AVX-512 and AVX2 F32/Q8 GEMV
implementations. Runtime CPU checks select AVX-512 where its required feature
set is present, then AVX2, with scalar execution for short columns and other
targets. Q8 paths sign-extend quantized weights, accumulate against F32
activations, and apply the existing per-row scale. The Safetensors Q8 loader
also has an AVX-512 row quantizer with scalar fallback. Model execution remains
single-threaded and does not use the global thread pool.

## Phase 4 status and constraints

- Release build uses the generic baseline plus isolated AVX2 translation
  units; no global `-march=native` remains. Model AVX2/AVX-512 kernels use
  compiler target attributes in the baseline-compiled model translation unit.
- F32 reference parity, Q8 format/quality, and the complete 16-test CTest suite
  pass on the available x86 host.
- The generated scalar kernel file was compiled separately without AVX2 flags.
  A non-AVX2 CPU or VM was not available for full runtime fallback testing.
- The pinned SmolLM benchmark is in
  [`benchmarks/results/phase4/smollm_f32_q8_model_kernels.json`](../../benchmarks/results/phase4/smollm_f32_q8_model_kernels.json).
  It records generic-build measurements with runtime kernel selection. Q8
  load/prefill/decode medians improved relative to Phase 3; F32 is mixed.
  These end-to-end results do not isolate kernel effects from ISA/compiler
  differences.
- No model inference thread-count control is wired to the public model API.
