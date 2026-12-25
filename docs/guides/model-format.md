# Model formats

BDNA reads a deliberately small set of formats. A valid container is not
enough: each adapter validates exact tensor names, shapes, dtypes, and finite
values for a known architecture.

## BDM1

The original native package format used with the synthetic
`bdna-tiny-decoder` fixture. It stores F32 weights and configuration expected
by the existing loader. Tests in `tests/test_model.c` generate a fixture at
runtime and check load, tokenizer, prefill, cached decode, generation, and
destroy.

## Safetensors subset (F32)

Supported:

- JSON header with tensor name, dtype `F32`, shape, and byte offsets;
- exact required tensor set for the chosen adapter;
- checked header length, offset, size, and overflow arithmetic;
- duplicate name rejection;
- finite F32 value checks;
- configured memory limit enforcement.

Not supported:

- arbitrary Safetensors models;
- BF16/F16/quantized tensor payloads;
- sharded checkpoints;
- arbitrary `metadata` that changes execution;
- GGUF or ONNX layout conversion.

### TinyStories adapter

`bdna_model_config_tinystories_byte_gpt` sets the exact architecture:
5 layers, width 128, 4 heads, head dim 32, MLP 512, context 256, vocabulary
256, tied embeddings. The checkpoint repository provides no `config.json`, so
the adapter is the only source of configuration.

### SmolLM Llama adapter

`bdna_model_config_load` parses a constrained JSON config for the exact
`LlamaForCausalLM` SmolLM-135M checkpoint. Tensor names are remapped in
`remap_llama_safetensors`. The tied output matrix is resolved to the input
embedding.

## BDQ8 v1

Serialized row-wise Q8 checkpoint format:

- Magic `BDQ8`, version 1, little-endian.
- Signed INT8 matrix rows with one F32 scale per output row.
- Rank-1 F32 tensors stored as-is.
- Validated dimensions, scales, truncation, duplicate names, and trailing
  bytes.
- Only valid for the Llama adapter on a little-endian host.

Write with `bdna_model_save_q8`; load with `bdna_native_model_load_q8_ex`.

## Format diagram

```mermaid
flowchart LR
    SF["model.safetensors\nF32"] -->|"strict validation"| F32["bdna_model_t\nF32 weights"]
    SF -->|"load_safetensors_q8_ex"| Q8["bdna_model_t\nINT8 rows + F32 scales"]
    Q8 -->|"bdna_model_save_q8"| BDQ8["model.bdq8\nBDQ8 v1"]
    BDQ8 -->|"load_q8_ex"| Q8
    F32 -->|"save_q8"| BDQ8
    BDM1["BDM1 package"] -->|"native_model_load"| F32
```

## Adding a format

1. Define an explicit config schema and reject unknown fields until their
   semantics are implemented.
2. Validate tensor names, shapes, dtypes, offsets, size arithmetic, and finite
   values before allocation.
3. Enforce a configured memory budget that covers weights, KV cache, and
   scratch.
4. Add malformed-input tests and an external pinned reference test.
5. Add a tokenizer adapter with tokenizer parity tests.
6. Document the revision, SHA-256, and license of the exact checkpoint.
