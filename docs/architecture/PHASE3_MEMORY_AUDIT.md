# Phase 3 Memory and Execution Audit

## Scope and baseline

This audit records the Phase 2 load path, Phase 3 measurements, and the
resulting memory changes. Existing uncommitted Phase 2 work and untracked
artifacts were preserved; no commits or pushes were made.

The configured repository `build/` directory had no test executables and its
CTest invocation could not run. The previously built Release tree at
`/tmp/bdna-phase2-smollm` ran its available 14 tests successfully, including
the pinned SmolLM reference test. The TinyStories checkpoint/reference files
were not available in the active Hugging Face cache, so those optional tests
were not included in that run.

## Current load and ownership flow

1. `bdna_native_model_load_safetensors_ex` validates the Safetensors header,
   names, dimensions, offsets, and F32 dtype, then reads each tensor directly
   into its model-owned F32 allocation. It no longer creates a BDM1 `tmpfile`
   or rewrites the complete checkpoint.
2. `bdna_native_model_load_safetensors_q8_ex` reads matrix rows into a bounded
   temporary row buffer, validates finite values, and immediately writes
   symmetric row-wise INT8 weights plus per-output-channel scales. One-
   dimensional RMSNorm tensors remain F32. It does not allocate or retain a
   full F32 model copy.
3. Both loaders validate the completed model and allocate the two F32 K/V
   caches and persistent scratch buffers. Q8 uses the same F32 activations and
   KV cache; only matrix weights and their row scales are quantized.
4. `bdna_model_reset` now invalidates the logical cache position and logits
   without clearing the allocated arrays. Each new token writes its current
   layer's K/V entry before attention reads it; reset/replay parity is covered
   by the reference harness.
5. Model-owned weights, metadata, caches, and scratch are released by
   `bdna_model_destroy`. The Python C API does not duplicate model weights. The
   Python reference test does instantiate its own Transformers model and is
   test-only.

## Baseline allocation inventory

Exact checkpoint tensor payloads and the expected KV/cache/scratch sizes are
derived from the pinned checkpoint metadata and model configuration. RSS
measurements are whole-process operating-system values and are kept separate
from these runtime-requested payload sizes.

| Allocation | Owner | Baseline size for SmolLM-135M | Lifetime / reuse | Required copy |
|---|---|---:|---|---|
| Safetensors header and descriptor table | Loader | Header is 30,368 bytes; descriptor table is temporary | Load only | No |
| Initial Safetensors-to-BDM1 conversion stream | Loader / tmpfs | Initial profile sampled `/tmp` use at 549,944 KiB, 525,464 KiB above its 24,480 KiB starting use | Initial Phase 3 baseline only; removed | Avoidable; direct loading removes it |
| F32 tensor payloads | `bdna_model_t` | 538,060,032 bytes | Until model destroy; read by all inference steps | One resident model representation required by F32 |
| Q8 matrix payloads and scales | `bdna_model_t` | 135,439,104 bytes for the pinned checkpoint, including F32 norms and row scales | Until model destroy; read by Q8 inference | Quantized runtime representation |
| Model object, weight structs, and names | `bdna_model_t` | 43,206 requested bytes for this checkpoint | Until model destroy | Metadata required |
| K and V KV cache | `bdna_model_t` | 94,371,840 bytes at 2,048 positions | Allocated at load; reused until destroy | Required for configured full context |
| Inference scratch and logits | `bdna_model_t` | 234,752 bytes requested by the current buffers; 239,360 bytes in the conservative budget formula | Allocated once; reused | Required working storage |
| Tokenizer tables | `bdna_model_tokenizer_t` | Not included in model budget; measured separately in Phase 3 profile | Until tokenizer destroy | Required for native BPE |
| Reference model and tensors | Transformers test process | Not a native runtime allocation | Reference test only | Test-only |
| Returned logits | C/Python caller | Caller-sized output buffer | Caller-controlled | `bdna_model_get_logits` copies from model-owned logits |

Checkpoint inspection found 272 F32 tensors, with a total payload of
538,060,032 bytes (513.13 MiB) and a 30,368-byte Safetensors header. The
configured KV cache is 90 MiB (94,371,840 bytes). The existing memory-budget
formula checks model weight storage + both KV arrays + a conservative scratch
estimate. It does not count object/name metadata, loader descriptors/header,
tokenizer memory, caller output buffers, C runtime, allocator overhead, or
whole-process RSS. Therefore the 1 GiB configuration is not a process-RSS
guarantee. Q8 weight storage includes INT8 matrices, F32 row scales, and F32
norms.

## Baseline execution notes

- `gemv` in `src/model/model.c` is a scalar row-major multiply-accumulate loop.
  The model's transformer path does not call the general GEMM implementation.
- Q/K/V, attention output, FFN gate/up, scores, logits, and hidden-state arrays
  are reused; no per-token scratch allocation was found in the inference loop.
- The project-wide `-march=native` is applied at build time. The model GEMV
  itself has no AVX2-specific runtime dispatch.
- F32 and Q8 weights are model-owned heap allocations; the loader does not mmap
  model weights.
- In the measured Phase 2 run, four-token prompt prefill was about 120.5 ms,
  four cached decode steps about 121.3 ms, and process peak RSS was 622,200
  KiB. This is whole-process peak RSS, not model-weight storage.

## Phase 3 measurement status

Profiles and raw measurements are in
[`PHASE3_MEMORY_BASELINE.md`](../benchmarks/PHASE3_MEMORY_BASELINE.md). The
load peak is sampled at 10 ms intervals, so very brief peaks may be missed.
Runtime allocation sizes remain distinct from measured RSS.
