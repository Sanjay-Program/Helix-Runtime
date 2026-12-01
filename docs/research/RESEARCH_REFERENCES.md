# Research references

Official documentation and primary repositories consulted on 2026-12-01.
The links support architectural descriptions only; they do not establish that
BDNA has run or matched any of these systems.

## Native inference and serving

- [llama.cpp repository](https://github.com/ggml-org/llama.cpp) — C/C++
  inference, model/backend ecosystem.
- [llama.cpp server guide](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
  — server options including continuous batching.
- [vLLM CPU installation](https://docs.vllm.ai/en/v0.20.0/getting_started/installation/cpu/)
  — CPU platform support and setup.
- [vLLM documentation](https://docs.vllm.ai/) — serving, model and backend docs.
- [TensorRT-LLM repository](https://github.com/NVIDIA/TensorRT-LLM) —
  NVIDIA LLM runtime and deployment workflows.
- [TensorRT-LLM architecture overview](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/arch_overview.md)
  — scheduler and KV-cache management structure.

## ONNX and optimized runtime

- [ONNX Runtime Execution Providers](https://onnxruntime.ai/docs/execution-providers/)
  — provider capability/partitioning model.
- [ONNX Runtime thread tuning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
  — intra/inter-op threads and pool configuration.
- [ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)
  — constant folding, node elimination and fusions.
- [ONNX Runtime GenAI Python API](https://onnxruntime.ai/docs/genai/api/python.html)
  and [C API](https://onnxruntime.ai/docs/genai/api/c.html) — model,
  tokenizer, generator and incremental token APIs.
- [OpenVINO performance hints](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/high-level-performance-hints.html)
  — latency/throughput modes.
- [OpenVINO CPU thread scheduling](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device/performance-hint-and-thread-scheduling.html)
  — CPU inference threads, streams and core scheduling.

## Frameworks and hardware-specific runtimes

- [MLX documentation](https://ml-explore.github.io/mlx/build/html/) and
  [unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)
  — Apple Silicon array and device model.
- [MLC LLM model compilation](https://llm.mlc.ai/docs/compilation/compile_models.html)
  and [introduction](https://llm.mlc.ai/docs/get_started/introduction) —
  target-specific model compilation.
- [PyTorch CPU thread control](https://docs.pytorch.org/docs/main/generated/torch.set_num_threads.html)
  — intra-op CPU thread configuration.
- [ExecuTorch desktop XNNPACK](https://docs.pytorch.org/executorch/stable/desktop-xnnpack.html)
  — CPU lowering and supported dtypes/quantization.
- [Hugging Face Candle](https://github.com/huggingface/candle) — Rust ML
  framework and inference examples.
- [Burn backend architecture](https://burn.dev/books/burn/building-blocks/backend.html)
  — backend/device selection and tensor dispatch.

## BDNA local evidence

- [Implementation inventory](../architecture/IMPLEMENTATION_INVENTORY.md)
- [Model execution audit](../architecture/MODEL_EXECUTION_AUDIT.md)
- [Competitive TinyStories results](../benchmarks/COMPETITIVE_COMPARISON.md)
- [Current baseline and rejected optimization experiments](../benchmarks/BASELINE_STATUS.md)
- [Benchmark methodology](../benchmarks/BENCHMARK_METHODOLOGY.md)
