# Competitive technical research

**Reviewed:** 2026-12-01
**Method:** official project documentation and repositories linked below.
This is an architecture/dependency review, not an apples-to-apples performance
comparison. No third-party source code has been copied into BDNA.

## Executive findings

BDNA is currently a small native CPU runtime with two narrow
reference-validated model paths. The most relevant near-term ideas are
measurable CPU operator work, explicit model/request ownership, and clear
model-format boundaries. Production serving systems such as vLLM and SGLang
solve a substantially different workload and bring much larger runtime and
hardware stacks; they are architectural references, not sensible core
dependencies for the current 8 GiB laptop target.

No performance comparison against these projects is claimed. A fair comparison
requires the same checkpoint, tokenizer, precision, context, prompt/output
length, thread count, hardware, software versions, build flags, and measurement
protocol.

## System-by-system review

| System | Purpose and why it exists | Performance/memory mechanisms | Hardware and complexity | BDNA recommendation | Main project license/dependency implications |
|---|---|---|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | Portable native inference, model conversion, CLI/server, and a tensor/backend layer for running local models. | GGUF metadata/weight packaging, many low-bit weight formats, CPU-specific kernels, backend offload, and hybrid CPU/GPU execution target memory bandwidth and constrained devices. These are design mechanisms, not a BDNA speed comparison. | Broad CPU ISA and multiple accelerator backends; medium-to-very-high maintenance cost across formats and hardware. | **Adapt concepts:** define explicit format/architecture contracts; evaluate GGUF import/export only after loader boundaries and licenses are designed. Do not copy ggml kernels as an unreviewed shortcut. | Main repository is MIT. GGUF conversion tools and model weights have separate dependency/model licenses; pin and audit them independently. |
| [vLLM](https://docs.vllm.ai/en/latest/) | High-throughput LLM serving, with broad model and API coverage. | PagedAttention, continuous batching, chunked prefill, prefix caching, quantization, and optimized execution graphs target KV fragmentation and GPU throughput. | Python/PyTorch-centered stack with CUDA/HIP and additional plugins; CPU support exists, but many flagship optimizations target accelerators. Very high integration and operations complexity. | **Adapt later:** request scheduler, per-request lifecycle, cache accounting, and serving metrics are useful only after BDNA has isolated contexts. Do not add vLLM as BDNA's core runtime dependency. | Main project is Apache-2.0. GPU libraries, plugins, and model assets have independent terms and installation requirements. |
| [SGLang](https://docs.sglang.io/) | Production serving for LLM and multimodal workloads, from a single accelerator to distributed deployments. | RadixAttention/prefix reuse, scheduling, and optimized kernels aim to reuse shared prefixes and improve serving throughput/latency. | Broad accelerator ecosystem; substantial Python, distributed-systems, and backend complexity. | **Adapt ideas later:** evaluate prefix-cache invariants and observability when BDNA has request contexts. Keep the CPU library independent. | Main repository is Apache-2.0; audit optional hardware packages and model licenses separately. |
| [MLC LLM](https://llm.mlc.ai/docs/) | Compiler-backed LLM deployment engine intended to target multiple platforms. | Compilation and target-specific code generation can specialize execution and package models for deployment; quantized formats reduce storage/traffic subject to quality tests. | Requires compiler/toolchain and model-conversion workflows; each target adds build and validation work. High complexity for a project that has not stabilized its architecture API. | **Research/adapt later:** useful backend/compiler boundary ideas. Defer integrating its stack until BDNA can state a stable operator and model contract. | Main repository is Apache-2.0. MLC/TVM and target runtimes add transitive build/runtime dependencies; review exact versions. |
| [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) | General inference runtime that assigns graph nodes/subgraphs to pluggable Execution Providers (EPs). | EP capability partitioning lets a graph use optimized hardware libraries; graph optimization and quantization tooling can reduce execution cost and improve deployment portability. | CPU plus many provider-specific GPU/NPU/accelerator libraries. Medium-to-high integration complexity; operator coverage and partition fallback must be measured. | **Adapt boundary, not wholesale:** an optional backend interface or ONNX interchange path may be useful later. Do not force the current custom model adapters through ONNX prematurely. | Main repository is MIT. Each EP has its own binary, driver, and license requirements; deployment package size can grow considerably. |
| [oneDNN](https://github.com/uxlfoundation/oneDNN) | Optimized deep-learning primitives such as matmul, convolution, and attention, used by larger frameworks. | Architecture-specific kernels and primitive selection can accelerate supported CPU/GPU shapes without BDNA maintaining every microkernel. | x64, AArch64, RISC-V CPUs and Intel GPUs per project documentation; integration/build surface is moderate. Actual wins depend on shape, threading, and dispatch overhead. | **Optional experiment:** compare against current GEMV/GEMM on pinned workloads before adding an optional backend. Keep scalar reference and avoid making it mandatory. | Apache-2.0. Adds a library/build dependency and possibly threading/runtime interactions; review exact oneDNN and ISA build configuration. |
| [XNNPACK](https://github.com/google/XNNPACK) | Efficient floating-point neural-network operators for mobile, server, and Web deployment. | Optimized operator kernels and architecture dispatch can reduce per-op latency for supported layouts/shapes. It is a kernel library, not a complete LLM model/serving system. | CPU-focused cross-platform library with architecture-specific paths; moderate build/integration effort and operator/layout adaptation. | **Optional operator candidate:** benchmark specific tensor operations against BDNA's kernels; do not replace the model engine or claim broad model support from a kernel dependency. | BSD-3-Clause (verify repository license at the pinned revision); review bundled dependencies and build options. |
| [OpenVINO](https://docs.openvino.ai/2025/about-openvino.html) | Intel toolkit for optimizing and deploying models on CPU, GPU, and NPU hardware. | Device-specific graph compilation and low-precision execution can improve performance and deployment on supported Intel systems. | Intel CPUs (x86/Arm), GPUs, and NPUs are documented; NPU/GPU claims require actual device coverage. High dependency and conversion/API integration cost. | **Optional backend/interoperability path:** strategically relevant to Intel hardware, but defer until there is an available device and end-to-end parity harness. | Main repository is Apache-2.0. Runtime plugins, drivers, and model conversion are separate deployment considerations. |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/) | NVIDIA-focused LLM engine/runtime with Python/C++ orchestration and GPU-specific optimizations. | In-flight batching, optimized kernels, quantization, KV-cache controls, and graph capture target NVIDIA throughput and GPU-memory utilization. | NVIDIA GPU, CUDA, and TensorRT stack; high hardware and build constraints. | **Do not adopt as core:** consider only as an optional NVIDIA backend if BDNA reaches stable model/context semantics and tests on real NVIDIA hardware. | Main repository is Apache-2.0; NVIDIA CUDA/TensorRT binaries and deployment stack carry independent requirements/terms. |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [paper](https://arxiv.org/abs/2205.14135) | Exact attention algorithms optimized around IO/memory traffic rather than materializing large intermediate attention matrices. | Tiling reduces high-bandwidth-memory traffic and intermediate storage for supported GPU workloads; exactness is distinct from approximate attention methods. | Implementations are GPU/toolchain/architecture-specific. Direct kernel adoption is not appropriate for the current CPU-only validated inference path. | **Adapt the algorithmic principle:** investigate tiled/streaming attention only if profiling shows attention memory traffic is material; independently test numerical parity on CPU. | BSD-3-Clause for the main repository. CUDA/toolchain constraints and upstream dependencies matter; review source/license before any code reuse. |

License labels above refer to the principal upstream repository, not a full
software bill of materials. Re-check the exact tag/commit, submodules,
optional backends, build artifacts, and model/tokenizer licenses before adding
any dependency or redistributing weights.

## Cross-cutting comparison

| Capability | Competitive pattern | Current BDNA position | Evidence-based action |
|---|---|---|---|
| Model architecture support | Explicit registries, format converters, and documented supported-model matrices | Two checkpoint-specific paths; no general registry | Add a second adapter only with pinned weights/config/tokenizer and an independent reference. |
| Quantization | Multiple weight and activation formats with hardware-specific kernels | SmolLM weight-only row-wise Q8; F32 KV and activations | Improve quality/perplexity and memory gates before adding INT4 or mixed precision. |
| CPU kernels | ISA dispatch and shape-specialized primitives, sometimes delegated to oneDNN/XNNPACK | Scalar/common SIMD plus separate model GEMV paths | Profile first; keep scalar correctness and benchmark shapes before integrating a library. |
| Accelerators | Backend/provider abstraction with device-specific runtime | No accelerator backend is established | Require real hardware, end-to-end numerical validation, and transfer-cost measurements. |
| KV and batching | Paged allocation, prefix reuse, continuous/in-flight batching | One mutable model-owned cache; no concurrency | Split immutable weights and request contexts before cache sharing or batching. |
| Graph execution | Optimized graph runtime, provider partitioning, compilation/capture | General graph utilities separate from validated model execution | Do not equate existing graph APIs with the model's execution engine. |
| Loading and memory | Conversion/mmap/streaming, allocator planning, GPU/host offload | Safetensors data is copied into owned model buffers; no mmap model path | Measure peak RSS and startup before evaluating zero-copy/mmap ownership. |
| Serving and APIs | Streaming, OpenAI-compatible endpoints, queues, cancellation, scheduling | Python wrapper only; no production server | Defer until contexts and C API ownership/versioning are stable. |
| Profiling | Per-stage metrics, operator traces, hardware counters, workload-specific benchmarks | Raw native/host memory and timing artifacts exist; operator timing is incomplete | Add non-perturbing profiles, and publish versions, flags, and raw data. |
| Security/deployment | Model validation, packaging, provider isolation, security policies | Bounded Safetensors/config checks; no fuzz campaign or server boundary | Prioritize parser fuzzing, allocation-failure tests, ABI tests, and explicit model trust boundaries. |

## Research sources

- [llama.cpp repository and README](https://github.com/ggml-org/llama.cpp)
- [vLLM documentation](https://docs.vllm.ai/en/latest/) and [repository](https://github.com/vllm-project/vllm)
- [SGLang documentation](https://docs.sglang.io/) and [repository](https://github.com/sgl-project/sglang)
- [MLC LLM documentation](https://llm.mlc.ai/docs/) and [repository](https://github.com/mlc-ai/mlc-llm)
- [ONNX Runtime Execution Providers](https://onnxruntime.ai/docs/execution-providers/) and [repository](https://github.com/microsoft/onnxruntime)
- [oneDNN repository](https://github.com/uxlfoundation/oneDNN)
- [XNNPACK repository](https://github.com/google/XNNPACK)
- [OpenVINO documentation](https://docs.openvino.ai/2025/about-openvino.html) and [repository](https://github.com/openvinotoolkit/openvino)
- [TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/) and [repository](https://github.com/NVIDIA/TensorRT-LLM)
- [FlashAttention repository](https://github.com/Dao-AILab/flash-attention) and [paper](https://arxiv.org/abs/2205.14135)
