# CPU efficiency

CPU efficiency is computed as cached decode calls divided by process CPU
seconds measured around each decode call. One CPU core-second is one second of
CPU execution on one logical processor. CPU utilization is process CPU time
divided by wall time; values near 100% indicate approximately one core
occupied. These data do not measure energy or instructions per token.

| Prompt | BDNA tokens/core-second | PyTorch 1-thread tokens/core-second | Derived ratio |
|---:|---:|---:|---:|
| 16 bytes / 32 steps | 3,199 | 215 | 14.85x |
| 64 bytes / 32 steps | 2,969 | 218 | 13.64x |
| 128 bytes / 32 steps | 2,508 | 200 | 12.53x |
| 192 bytes / 32 steps | 2,190 | 208 | 10.52x |
| 255 bytes / 1 step | 2,252 | 195 | 11.53x |

For these single-thread comparisons, both processes used approximately one
CPU core during decode. BDNA's higher measured tokens/core-second is consistent
with its much lower isolated decode latency. It does not show greater
system-wide energy efficiency, since no trustworthy per-process energy meter
was available.

Hardware performance counters were unavailable through the current `perf`
environment; the requested `task-clock` event could not be opened. Cache
misses, IPC, context-switch overhead attributed per operator, and CPU
frequency during each sample were therefore not measured. The host governor
was `powersave`, and other applications were active.

For PyTorch's 128-byte prompt / 32-step case, process CPU time rises with
thread count while performance collapses at eight threads. This indicates
oversubscription/host contention or thread-pool overhead, but does not identify
which mechanism dominates.
