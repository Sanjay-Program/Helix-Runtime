# BDNA competitive gap analysis

**Evidence cutoff:** 2026-12-01. The cross-runtime “Measured” claims below
refer to local BDNA/PyTorch TinyStories results; Phase 3 SmolLM measurements
are reported separately and are not competitor comparisons.

This analysis predates the final Phase 4 CPU portability changes. For current
implementation and portability status, see the
[current-state audit](../BDNA_CURRENT_STATE_AUDIT.md) and
[competitive technical research](../BDNA_COMPETITIVE_TECHNICAL_RESEARCH.md).

## What is demonstrated

- **Measured:** the narrow native TinyStories path has much lower whole-process
  RSS than the local PyTorch process and higher cached decode throughput in
  this one-thread synthetic benchmark.
- **Measured:** prefill at 64–255 bytes is slower than PyTorch in the fresh
  paired campaigns; a 255-byte prompt plus one decode step also has worse
  end-to-end latency.
- **Measured:** all tested native logits and greedy tokens pass the pinned
  PyTorch parity gate.
- **Not established:** advantage over llama.cpp, ONNX Runtime, OpenVINO, vLLM,
  or any common pretrained architecture.

See [competitive comparison](../benchmarks/COMPETITIVE_COMPARISON.md) and
[current baseline status](../benchmarks/BASELINE_STATUS.md). Do not treat
whole-process PyTorch RSS as model-weight memory.

## Gaps, ordered by dependency

| Gap | Current state | Why it matters | First evidence-based milestone |
|---|---|---|---|
| Portable CPU binaries | Global `-march=native`; no verified baseline-ISA fallback binary. | A runtime cannot safely dispatch around instructions already emitted into generic code. | Separate generic and ISA-targeted objects, then test on a CPU/VM without AVX2. |
| Prefill throughput | Sequential per-token path; loses against PyTorch for 64–255 byte prompts. | Prompt-heavy workloads and time-to-first-token are directly affected. | Build causal batched prefill for the verified model and compare full logits/cache to reference. |
| Kernel evidence | GEMV is 47.3% of simulated instruction count in one profiling workload; two candidate changes were not retained. | Existing SIMD declarations do not demonstrate useful model speed. | Kernel microbench by shape, stable interleaved A/B, and end-to-end parity. |
| Model ecosystem | Two exact external checkpoints verified; no general tokenizer or architecture registry. | Tiny byte-GPT and one fixed SmolLM adapter do not represent broad Llama/Qwen/Mistral workflows. | Add an adapter only with pinned config/tokenizer/weights and independent reference tests. |
| Quantized LLMs | Row-wise Q8 has limited quality evidence for pinned SmolLM; no INT4 or other quantized checkpoint support. | Quality cannot be generalized from one checkpoint and a small prompt set. | Expand held-out quality evaluation and require a named format's accuracy, RSS, load, prefill and decode gates. |
| Memory and loading | Direct F32/Q8 Safetensors loading removes the full temporary BDM1 file; no general mmap weight ownership. | Process RSS, allocator overhead, and cache residency still exceed payload size. | Extend profiles to additional models and design mmap ownership only with explicit lifetime rules. |
| Contexts and serving | KV state is mutable per model; no multi-request service semantics. | Limits concurrency and risks state sharing if naively parallelized. | Separate immutable weights/context and test isolation before queues/batching. |
| Profiling and reproducibility | Whole-phase timings exist; hardware events unavailable on this host. | Operator claims and optimization decisions need traceable evidence. | Add opt-in internal operator timing and keep raw profiles, versions and commands. |

## Learnings worth adopting (not cloning)

- llama.cpp and ExecuTorch demonstrate the value of explicit CPU kernels and
  model/export coverage rather than format-only claims.
- ONNX Runtime demonstrates an explicit execution-provider boundary and
  semantics-preserving graph optimization.
- OpenVINO and ONNX Runtime expose thread/latency/throughput controls; BDNA
  should make scheduling choices visible and benchmarked.
- vLLM and TensorRT-LLM prioritize request scheduling and KV-cache management
  for serving. These are later milestones after BDNA's context lifecycle is
  safe.
- MLC's compiled target libraries may be useful for deployment, but they add
  conversion and compatibility artifacts; they are premature before the model
  registry and numerical oracle stabilize.

These are architectural observations from official sources in
[RESEARCH_REFERENCES.md](./RESEARCH_REFERENCES.md), not local performance
measurements.

## Work not yet justified

Do not start a GPU backend, speculative decoding, broad format import, MoE
serving, or large-model benchmark campaign before portable CPU execution,
batched prefill, and a second reference-validated model exist. There is no
evidence from this host that these changes would improve BDNA's present
workloads.
