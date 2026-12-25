# Model loading

Source: `src/model/model.c`, `include/bdna_model.h`.

## Supported inputs

| Input | Adapter | Config source |
|---|---|---|
| BDM1 F32 package | `bdna_native_model_load` | Legacy key/value config or synthetic fixture config |
| Safetensors F32 | `bdna_native_model_load_safetensors(_ex)` | `bdna_model_config_tinystories_byte_gpt` or `bdna_model_config_load` JSON |
| Safetensors to Q8 | `bdna_native_model_load_safetensors_q8_ex` | SmolLM Llama config only |
| BDQ8 v1 | `bdna_native_model_load_q8_ex` | SmolLM Llama config with `weight_format = BDQ8` |
| Save Q8 | `bdna_model_save_q8` | Writes BDQ8 v1 for a loaded SmolLM model |

The loader validates the exact expected tensor names and shapes per adapter.
It is not a general Safetensors registry.

## Loading pipeline

```mermaid
flowchart TD
    CFG["bdna_model_config_load / tinystories_byte_gpt"] --> VAL["bdna_model_config_validate"]
    VAL --> OPEN["open weights file, stat size"]
    OPEN --> PARSE["parse header / JSON / BDM1 bounds"]
    PARSE --> ENTRIES["validate tensor names, dtypes, shapes,\noffsets, duplicates, finite F32 values"]
    ENTRIES --> BUDGET["check memory_limit_bytes\nweights + KV + conservative scratch"]
    BUDGET --> ALLOC["allocate model-owned weight storage"]
    ALLOC --> COPY["copy or quantize tensor payloads"]
    COPY --> MODEL["bdna_model_t ready"]
```

### Configuration

`bdna_model_config_t` includes architecture, weight format, vocabulary size,
hidden/intermediate sizes, layer/head counts, head dimension, context length,
special token IDs, RMSNorm epsilon, RoPE theta, memory limit, and tied
embedding flag.

`bdna_model_config_load` accepts the legacy key/value format and a constrained
root-level JSON schema for the Llama path. It rejects:

- duplicate or conflicting fields;
- malformed types and numbers;
- unknown root keys;
- non-null RoPE scaling;
- non-SiLU Llama activation;
- attention/MLP biases;
- nonzero attention dropout;
- unsupported tensor-parallel settings.

`bdna_model_config_tinystories_byte_gpt` sets the exact TinyStories
architecture. The checkpoint repository does not provide a `config.json`; the
adapter supplies the only supported values.

### Safetensors validation

The strict loader checks:

- header length and JSON syntax/limits;
- tensor count and duplicate names;
- required tensor set, exact shapes, and F32 dtype;
- offset and size arithmetic for overflow and file bounds;
- finite F32 weight values;
- configured memory limit before allocation;
- malformed/truncated files with error codes and diagnostics.

Tests: `tests/test_safetensors.c` (malformed cases, duplicates, wrong dtype,
bad offsets, overflow, missing weights, infinite weights/config, budget
rejection) and `tests/test_external_model.c` (real checkpoint, only when
configured).

### Q8 and BDQ8

- `bdna_native_model_load_safetensors_q8_ex` quantizes matrix weights to
  symmetric per-output-row INT8 during loading. Norms, activations, scales, and
  KV cache stay F32.
- `bdna_model_save_q8` writes `BDQ8` version 1: little-endian header, signed
  INT8 row data, F32 per-row scales, rank-1 F32 tensors, and an exact section
  layout. Malformed headers, dimension mismatches, truncation, duplicate names,
  and trailing bytes are rejected.
- `tests/test_llama_quantized.c` covers the format round-trip when the SmolLM
  fixture is configured.

## Model-owned memory

`bdna_model_get_memory_stats` reports:

| Field | Meaning |
|---|---|
| `weight_bytes` | Tensor payload including Q8 row scales; excludes allocator overhead |
| `metadata_bytes` | Model object, tensor descriptors, tensor-name bytes |
| `kv_cache_bytes` | KV allocations |
| `scratch_bytes` | Conservative scratch allocation |
| `total_requested_bytes` | Requested sum |
| `allocation_count` | Number of tracked allocations |
| `weight_count` | Number of loaded tensors |
| `quantized` | Nonzero for Q8 |

The limit is a pre-allocation model budget, not a process RSS limit. Tokenizer
tables, loader temporaries, caller buffers, and allocator overhead are outside
it.

## Failure modes

| Error | Likely cause |
|---|---|
| `BDNA_ERR_UNSUPPORTED` | Architecture, format, or config field not supported |
| `BDNA_ERR_CORRUPT` | Bad header, offsets, tensor names/shapes, non-finite values |
| `BDNA_ERR_NOMEM` | Configured memory limit exceeded or allocation failed |
| `BDNA_ERR_IO` | File open/read/seek failure |
| `BDNA_ERR_INVALID` | Null or malformed arguments |
