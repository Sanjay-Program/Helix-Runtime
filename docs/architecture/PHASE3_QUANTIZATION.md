# Phase 3 Weight-Only INT8 Design

## Supported scope

The initial quantized inference path supports only the pinned
`HuggingFaceTB/SmolLM-135M` checkpoint and this adapter's Llama architecture.
The existing F32 Safetensors loader remains the default. Quantization is
explicitly selected through `bdna_native_model_load_safetensors_q8_ex`; it
does not change existing loading behavior.

All two-dimensional row-major weights, including token embeddings and the
output projection, use symmetric per-output-channel INT8. One-dimensional
RMSNorm weights remain F32. Activations and the K/V cache remain F32, so this is
weight-only quantization, not dynamic-activation or KV-cache quantization.

## Quantization and execution

For each output row, the loader computes `max_abs`, then sets
`scale = max_abs / 127`. An all-zero row uses scale `1`. Each weight is rounded
to the nearest integer, with halfway values rounded away from zero, and clamped
to `[-127, 127]`. `-128` is reserved and rejected in serialized files.
Non-finite source weights and invalid/non-positive scales are rejected.

For each row, inference computes the dot product between F32 activations and
the signed INT8 values using F32 accumulation, then multiplies by the F32 row
scale. Norms are applied in F32. No full-size F32 copy of the matrix weights is
retained; the Safetensors loader quantizes one row at a time using a temporary
row buffer. Q8 and F32 use the same RMSNorm, attention, RoPE, residual,
activation, and F32 KV-cache code.

## BDQ8 version 1 serialization

The `bdna_model_save_q8` / `bdna_native_model_load_q8_ex` API uses a separate,
versioned binary file format:

1. Four-byte magic `BDQ8`.
2. Little-endian `u32` version (`1`) and tensor count.
3. For each tensor: little-endian `u32` name-byte count, UTF-8 name bytes,
   little-endian `u32` rank, little-endian `u32` representation, then one
   little-endian `u64` dimension per axis and a little-endian `u64` element
   count.
4. Representation `1` is a rank-2 row-wise INT8 matrix: little-endian `u64`
   row-scale count (equal to the number of rows), signed INT8 values in
   row-major order, then one IEEE-754 binary32 little-endian scale per row.
5. Representation `0` is a rank-1 F32 tensor, stored as IEEE-754 binary32
   little-endian values. This currently carries RMSNorm weights.

The external model configuration is required when loading. For BDQ8 files set
`weight_format` to `BDQ8`; Safetensors source loading continues to use
`safetensors`. The reader rejects unsupported ranks/representations, invalid
dimensions and scale counts, duplicate names, `-128` values, non-finite or
non-positive scales, truncation, trailing bytes, and model-shape mismatches.
The format currently requires a little-endian host.

## Validation and known limits

- `llama_smollm_q8_format` checks a 256 MiB budget that rejects F32 loading but
  admits Q8, verifies Q8 storage size, saves and reloads BDQ8, checks exact
  logits after round-trip, and rejects a malformed header.
- `llama_smollm_q8_quality` compares the quantized runtime to the pinned F32
  Transformers reference over four prompts, 53 logits vectors, and cached
  decode.
- Only the exact SmolLM checkpoint has Q8 reference-quality evidence. Other
  Llama variants, TinyStories, Q4, alternate row groupings, quantized norms,
  quantized KV, and non-little-endian BDQ8 are not supported or verified.
- The runtime memory budget counts quantized tensor payloads, F32 row scales,
  KV cache, and conservative scratch. It excludes allocator overhead, model
  metadata, tokenizer, caller buffers, and process-wide libraries.

See [memory measurements](../benchmarks/PHASE3_MEMORY_BASELINE.md) and
[quantization results](../benchmarks/QUANTIZATION_RESULTS.md).
