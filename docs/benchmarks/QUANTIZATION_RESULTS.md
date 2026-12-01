# Quantization results

No quantized TinyStories comparison was run.

| Runtime | F32 | F16 / BF16 | INT8 | INT4 |
|---|---|---|---|---|
| BDNA native | Measured | Unsupported for this checkpoint | Unsupported | Unsupported |
| PyTorch CPU | Measured F32 reference path | Not tested | Not tested | Not tested |
| llama.cpp | Not locally available; compatibility not established | N/A | N/A | N/A |
| ONNX Runtime / GenAI | Not installed/exported | N/A | N/A | N/A |

No model-size reduction, speedup, perplexity change, logit deviation, or task
quality result is claimed. Quantization would need a format-aware conversion,
numerical parity/quality gates, and the same prompt and decode workload before
it can be compared fairly.

The supplied TinyStories checkpoint is F32 and has tied embeddings. The
current BDNA adapter validates that exact F32 architecture; it is not a
general-purpose quantized model loader.
