# BDNA competitive gap analysis

**Evidence cutoff:** 2026-12-01. “Measured” below means local BDNA/PyTorch
TinyStories results only; architectural comparison is separately labeled.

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
| Model ecosystem | One external model/architecture verified; no general tokenizer or architecture registry. | Tiny byte-GPT does not represent popular Llama/Qwen/Mistral model workflows. | One complete dense architecture plus tokenizer/format mapping and independent reference tests. |
| Quantized LLMs | Quantization helper APIs exist; no quantized pretrained inference/quality result. | Larger models are infeasible in F32 on this 7.4 GiB system. | Implement one named encoding and report accuracy, RSS, load, prefill and decode. |
| Memory and loading | Safetensors adapter copies through temporary BDM1; no general mmap weight ownership. | Extra peak memory, load time and model scale are constrained. | Profile load and peak memory; then design safe direct/mmap ownership. |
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
