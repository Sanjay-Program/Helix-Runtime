# Paper outline (draft, not submitted)

**Working title:** "BDNA: An Experimental Native C Runtime for Verified
Small-Model Transformer Inference on the CPU"

**Status:** draft outline only. No submission, acceptance, or peer review has
occurred. Text below separates measured findings from hypotheses.

**Possible venues:** a reproducible systems engineering report, a software
paper (for example a Journal of Open Source Software submission after
community review), a technical blog series, or a systems demonstration.

## 1. Abstract

Describe BDNA as a small C17 runtime with explicit tensor, graph, memory,
SIMD-dispatch, and model-loading surfaces. State that two exact pretrained
checkpoints are validated against independent reference implementations, that
the scope is CPU-only single-request inference, and that the main contribution
is reproducibility and transparent measurement rather than a new algorithm.
Mention the measured host-specific results and the unresolved limitations.

## 2. Introduction

- Motivation: understanding and controlling the full inference stack in
  readable C.
- Problem: many inference stacks are large and opaque; small-model CPU
  inference is still useful for learning and research.
- Contribution: an auditable native runtime with reference parity evidence,
  a narrow but honest model adapter set, and retained raw benchmark data.
- Non-goals: production serving, general model compatibility, accelerators,
  training pipelines.

## 3. Design goals

1. Native C17, small dependency surface (pthreads, libm, PCRE2).
2. Explicit ownership and memory budgets.
3. Runtime-gated SIMD with a portable scalar fallback.
4. Strict model format validation tied to exact architectures.
5. Reproducible measurements and explicit evidence labels.
6. Compatibility with existing public APIs.

## 4. Architecture

- Layered component map: public headers, core, graph, ops/NN, SIMD, model
  runtime, Python bindings.
- Separation between the general tensor/graph library and the model-local
  execution path.
- Ownership model: immutable weights, mutable KV/scratch/logits state, explicit
  contexts.

Include diagrams from `docs/architecture/overview.md` and
`docs/architecture/inference-pipeline.md`.

## 5. Implementation

- Tensor descriptors, strides, views, workspace and arena allocation.
- Graph IR, Kahn topological execution, partial optimizer and autograd.
- SIMD detection with CPUID/XCR0 checks, isolated AVX2/FMA translation units,
  guarded AVX-512 model kernels, NEON code.
- Loaders: BDM1, strict Safetensors F32, constrained config JSON, BDQ8 v1.
- Model execution: byte-GPT and Llama blocks, KV-cache prefill/decode,
  sampling.
- Python `ctypes` boundary.

## 6. Experimental methodology

- Host and toolchain inventory.
- Workloads: pinned TinyStories and SmolLM-135M checkpoints; fixed prompts;
  greedy decoding; separate prefill and decode timing.
- Warm-ups, repetitions, raw samples, medians/ranges, memory measurement.
- Reference parity setup: pinned PyTorch `gpt.py` and Transformers F32.
- Honest limits: shared host, changing load, no energy measurement, no fair
  comparison against llama.cpp/ONNX Runtime/vLLM.

## 7. Correctness validation

- TinyStories: 38 logit vectors, 9,728 values, max absolute error
  `1.7166138e-5`, cosine similarity `0.999999999999929`, 38/38 greedy tokens.
- SmolLM F32: 53 vectors, max absolute error `1.0299683e-4`, 53/53 top-1,
  12 tokenizer fixtures.
- SmolLM Q8: 48/53 top-1, +7.36% prompt perplexity, 16/16 greedy steps.
- Malformed-input tests for Safetensors and config; unit tests for tensors,
  graphs, dispatch, and model lifecycle.
- State the remaining gaps: no fuzzing, incomplete sanitizer coverage.

## 8. Performance evaluation

- Report the TinyStories one-thread comparison with the exact PyTorch path:
  BDNA cached decode 2,291–3,306 steps/s and 17.3–17.7 MiB peak RSS;
  PyTorch 193–239 steps/s and 277.8 MiB; PyTorch faster for longer-prompt
  prefill.
- Report the SmolLM F32/Q8 short-workload medians and their wide load-time
  ranges.
- Separate measured facts from explanation. Mark prefill optimization,
  threading, and memory mapping as future hypotheses, not results.

## 9. Limitations

- Two checkpoints; no general model support.
- Serial prefill, single-threaded model execution.
- One mutable context per model; context concurrency not stress-tested.
- Q8 quality coverage is narrow; INT4 is absent.
- No accelerator backend, serving layer, or general tokenizer.
- Global `-ffast-math`; sanitizer and portability gaps.

## 10. Future work

- Held-out Q8 quality and perplexity evaluation.
- Per-request context isolation and lifecycle tests.
- Causal batched prefill with per-position parity.
- Exact adapters for additional architectures with pinned fixtures.
- Stable versioned C ABI and Python ABI checks.
- Optional accelerator backend only after working hardware and parity tests.

## 11. Reproducibility

- Repository URL, commit hash, build commands, test commands.
- Pinned checkpoint revisions and SHA-256 hashes, kept outside the repository.
- Raw result paths and environment metadata.
- Scripts listed in `benchmarks/REPRODUCIBILITY.md`.
- Clear statement that raw samples and scripts are the evidence.

## 12. References

- Vaswani et al., "Attention Is All You Need" (2017).
- Su et al., RoFormer / RoPE (2021).
- Shazeer, GLU variants / SwiGLU (2020).
- Ainslie et al., GQA (2023).
- `holland202/tiny-stories-1m` pinned repository and model card.
- `HuggingFaceTB/SmolLM-135M` pinned repository and model card.
- Safetensors format specification.
- PCRE2 documentation.
- PyTorch and Transformers documentation.
- Prior BDNA internal audits (`docs/BDNA_CURRENT_STATE_AUDIT.md`,
  `docs/architecture/MODEL_COMPATIBILITY.md`).

## Claim checklist before any submission

- [ ] Every number has a raw artifact and an environment record.
- [ ] Cross-runtime claims use the same model and protocol.
- [ ] "First", "fastest", "production-ready", and "supports X" claims are
      removed unless independently verified.
- [ ] Author list, license, and artifact availability are confirmed.
- [ ] Co-author/venue requirements are met.
