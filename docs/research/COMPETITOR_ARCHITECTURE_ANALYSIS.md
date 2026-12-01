# Competitor architecture analysis

**Research checked:** 2026-12-01. This is an analysis of publicly documented
architectures, not a local performance benchmark. BDNA has only a local
TinyStories / PyTorch comparison; see
[baseline status](../benchmarks/BASELINE_STATUS.md).

| Runtime | Documented approach and strengths | Trade-offs / BDNA lesson |
|---|---|---|
| llama.cpp | Native C/C++ inference across CPUs and accelerators; GGUF model workflow, quantized weights, CLI/server and continuous batching are documented in its [README](https://github.com/ggml-org/llama.cpp) and [server guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md). | Large format/kernel ecosystem and backend complexity. Adopt explicit format contracts, CPU-focused kernels and workload benchmarks; do not copy all backends or claim GGUF support prematurely. |
| ONNX Runtime | Execution Providers partition graphs onto available backends; CPU execution, thread pools and graph fusions are documented in its [EP overview](https://onnxruntime.ai/docs/execution-providers/), [thread tuning guide](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) and [graph optimization guide](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html). | Export quality and provider coverage affect results; offline optimization may add artifact/version complexity. Adopt explicit backend contracts and parity-checked graph rewrites. |
| ONNX Runtime GenAI | Adds model/tokenizer, generator, search-parameter and streaming-token APIs over ONNX Runtime, documented in its [Python API](https://onnxruntime.ai/docs/genai/api/python.html) and [C API](https://onnxruntime.ai/docs/genai/api/c.html). | Requires a compatible prepared model and does not eliminate export/architecture work. Do not equate ONNX file loading with correct generation. |
| OpenVINO | CPU plugin exposes latency/throughput hints, thread and stream scheduling controls, with settings chosen for model/device in [performance hints](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/high-level-performance-hints.html) and [CPU scheduling](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device/performance-hint-and-thread-scheduling.html). | Intel-oriented tuning and model conversion are dependencies. Adopt transparent performance modes and measurement-driven thread choices, not hidden defaults that cannot be reproduced. |
| vLLM | PagedAttention, continuous batching and quantization are prominent; the [CPU installation guide](https://docs.vllm.ai/en/v0.20.0/getting_started/installation/cpu/) documents x86 and Arm CPU inference/serving options. | Its principal value is serving throughput and the full runtime dependency stack; local laptop suitability must be checked, not assumed. Adopt request-aware KV/cache design only after BDNA contexts are isolated. |
| TensorRT-LLM | GPU-centered runtime with higher-level LLM APIs, parallelism and scheduler/KV-cache management; see [NVIDIA's repository](https://github.com/NVIDIA/TensorRT-LLM) and [architecture overview](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/arch_overview.md). | NVIDIA hardware and build/runtime coupling are material constraints. Do not make GPU support a CPU build prerequisite. |
| MLX | Lazy array execution and CPU/GPU operations over Apple Silicon unified memory are described in [MLX documentation](https://ml-explore.github.io/mlx/build/html/) and its [unified memory guide](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html). | Specialized for Apple Silicon; its memory model is not portable to this Intel/Linux host. Learn from explicit device/operation boundaries, not the hardware assumption. |
| MLC LLM | Compiles model libraries for target platforms/backends and can ship precompiled libraries; see [model compilation](https://llm.mlc.ai/docs/compilation/compile_models.html) and [project introduction](https://llm.mlc.ai/docs/get_started/introduction). | Requires conversion/compilation pipeline and target-specific artifacts. Consider offline specialization only after BDNA has stable architecture metadata and a correct reference path. |
| PyTorch | Flexible operator/runtime reference; CPU intra-op thread count is explicitly controlled with [`torch.set_num_threads`](https://docs.pytorch.org/docs/main/generated/torch.set_num_threads.html). | Framework RSS includes substantial runtime overhead and is not weight memory. Use as a reference only with matching precision, model, input, cache semantics and thread limits. |
| ExecuTorch | Export/lower workflow and backend delegates; XNNPACK targets optimized CPU kernels on Arm/x86 and supports FP32/FP16 and quantized operators per its [desktop XNNPACK guide](https://docs.pytorch.org/executorch/stable/desktop-xnnpack.html). | Exported operator support is backend-specific. Adopt explicit lowering/quantization coverage tests; do not assume an exported graph will execute fully on a backend. |
| Candle | Minimal Rust ML framework with CPU/GPU inference and a model ecosystem; see [Hugging Face Candle](https://github.com/huggingface/candle). | Framework-level flexibility remains distinct from a stable deployment model format. Study lightweight deployment and explicit model implementations. |
| Burn | Backend-independent tensor surface with runtime/device-selected implementations across wgpu, Vulkan, Metal, WebGPU and CUDA described in [backend architecture](https://burn.dev/books/burn/building-blocks/backend.html). | General backend abstraction may not supply the best LLM kernels automatically. Adopt only after profiling shows a useful abstraction boundary. |

## Evidence classification

- Statements above describe project documentation or published repository
  architecture as linked; they are not independently validated benchmark
  claims.
- No competitor binary was executed locally in this phase.
- The only competitor measured locally is CPU PyTorch on the exact TinyStories
  checkpoint, under the configuration in
  [BENCHMARK_METHODOLOGY.md](../benchmarks/BENCHMARK_METHODOLOGY.md).
- Hardware and model support change. Re-check the linked versioned
  documentation before selecting an integration.
