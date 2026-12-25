# Model Support

## Implemented and tested

| Path | Status | Scope |
|---|---|---|
| BDM1 | Tested | Existing F32 native package and synthetic `bdna-tiny-decoder` lifecycle |
| TinyStories Safetensors | Reference-tested | Exact byte-GPT checkpoint/config adapter; optional external checkpoint tests require an available local fixture |
| Llama Safetensors F32 | Reference-tested | Exact pinned SmolLM-135M checkpoint, tokenizer, and tested prompts |
| Llama Safetensors to Q8 | Limited reference-tested | Row-wise symmetric INT8 weights; only pinned SmolLM quality evidence |
| BDQ8 v1 | Tested | Little-endian serialized row-wise Q8 plus F32 norms |

These are checkpoint- and architecture-specific claims. A Safetensors file is
not accepted as a general model merely because its container is valid.

## Configuration schema

`bdna_model_config_load` supports the legacy key/value format and a constrained
root-level JSON schema for the supported Llama path. It rejects duplicate or
conflicting fields, malformed types/numbers, unknown root keys, non-null RoPE
scaling, non-SiLU Llama activation, attention/MLP biases, nonzero attention
dropout, and unsupported tensor-parallel settings. It accepts known metadata
fields that do not alter model execution.

This is not a general Transformers config parser. New model families require
an explicit config mapping, tensor-name and shape validation, tokenizer
support, and independent reference tests. Unsupported keys must not be added
to the allowlist until their semantics are understood.

## Not established

- General Llama-family quality or arbitrary Hugging Face model compatibility.
- Qwen, Mistral, Gemma, Phi, GGUF, sharded checkpoints, mmap-backed weights.
- A new second-checkpoint regression in this Phase 4 run; TinyStories
  checkpoint assets were not available, while SmolLM was.
- A reusable public architecture registry.

See the [model execution audit](./MODEL_EXECUTION_AUDIT.md) and
[compatibility matrix](./MODEL_COMPATIBILITY.md).
