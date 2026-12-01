# Memory comparison

## Measured process memory

| Case | BDNA peak RSS | PyTorch peak RSS | Derived RSS reduction |
|---|---:|---:|---:|
| 16-byte prompt / 32 cached decode calls | 17.32 MiB | 277.78 MiB | 93.8% |
| 128-byte prompt / 32 cached decode calls | 17.45 MiB | 277.78 MiB | 93.7% |
| 255-byte prompt / 1 cached decode call | 17.45 MiB | 277.78 MiB | 93.7% |

These are whole-process `ru_maxrss` measurements, not model-only or
allocation-level measurements. The PyTorch value includes the Python runtime,
PyTorch libraries, loaded model, and the benchmark process. The result supports
a lower process footprint for this native executable on this host; it does not
prove that BDNA stores weights more compactly or that another native runtime
would use comparable overhead.

The PyTorch matrix runs all prompt cases in one process, so its value is a
process-wide high-water mark and is not reset between cases. The native runner
launches one executable per case. This matches the user-visible runtime
footprint question but is not an isolated comparison of model-only allocations.

![Peak process RSS](assets/tinystories_peak_rss.svg)

## Not separately measured

- Resident model weight allocations versus the 4,078,168-byte checkpoint file.
- Peak and steady KV-cache allocations, temporary workspace, or allocator
  fragmentation.
- Peak memory during prefill versus decode as separate phases.
- Cold-load peak memory.
- Memory under concurrent requests, batching, or longer contexts.

For context only, a full F32 K/V cache for five layers, 256 positions, width
128, and separate K and V tensors has a theoretical payload of
`5 * 256 * 128 * 2 * 4 = 1,310,720 bytes` (1.25 MiB). This is derived from the
architecture dimensions, not a measurement of the implementation's allocation
strategy.

The PyTorch process reached 277.78 MiB in the single-thread rerun; process
peak varied as the harness ran multiple prompt cases. This is intentionally
reported as runtime-inclusive RSS. No memory-limit pressure or swapping was
attributed to an individual benchmark process.
