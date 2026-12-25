# Memory Management

## Current ownership

`bdna_model_t` owns weight descriptors, names, F32 or Q8 weight payloads,
per-row scales, the two F32 KV arrays, inference scratch, and logits. The
tokenizer has a separate handle and lifetime. `bdna_model_destroy` releases
model-owned allocations; `bdna_model_reset` invalidates logical cache
positions/logits without clearing the entire KV allocation.

The existing `bdna_model_get_memory_stats` reports requested model payload,
metadata, cache, scratch, total bytes, and allocation counts. The configured
memory limit is a pre-allocation model budget, not an operating-system process
RSS limit. It does not include tokenizer tables, loader header/descriptors,
temporary row buffer, caller buffers, allocator fragmentation, or shared
libraries.

## SmolLM profiles

For context 2,048, the F32 KV cache is 94,371,840 bytes (90 MiB).
Phase 3 requested model totals were 632,709,830/230,088,902 bytes for
F32/Q8, with full-context process RSS of 627,344/233,228 KiB.

The Phase 4 full-context profile reran the same 2,048-token workload on the
generic-baseline build with final runtime-dispatched kernels. F32/Q8
full-context RSS was 627,388/233,164 KiB; requested totals remained
632,709,830/230,088,902 bytes. Full-context prefill took 100.43/57.02 seconds.
Sampled model-load peaks were 530,928/140,008 KiB.
The host had 8 GiB RAM and over 1.2 GiB available at the lowest measured point.
Raw output is in
[`smollm_f32_memory.json`](../../benchmarks/results/phase4/smollm_f32_memory.json)
and
[`smollm_q8_memory.json`](../../benchmarks/results/phase4/smollm_q8_memory.json).
Short-prompt benchmark peak RSS differs from full-context RSS and must not be
compared as if it were the same workload.

Direct Safetensors load removed the full-checkpoint temporary BDM1 file. Q8
quantizes rows during loading and does not retain a full duplicate F32 model.
Both paths still copy weight bytes into owned allocations; mmap is not
implemented.

## Phase 4 gaps

- Context capacities 128, 512, 1,024, and 2,048 were measured, and the full
  2,048-token context was separately profiled. In the capacity sweep, the
  requested KV allocation scales as expected, while model-load RSS stays
  nearly constant because the zeroed cache is lazily committed; see
  [`smollm_context_scaling.json`](../../benchmarks/results/phase4/smollm_context_scaling.json).
- No shared immutable model/per-request context split or dynamic cache exists.
- No hard RSS limit, tokenizer budget, memory mapping, or fragmentation
  accounting is claimed.
- Allocation-failure cleanup and arithmetic guards exist in the core load path,
  but broader allocator/failure injection coverage remains necessary.

Raw Phase 3 profiles are retained under
[`benchmarks/results/phase3_memory/`](../../benchmarks/results/phase3_memory/).
