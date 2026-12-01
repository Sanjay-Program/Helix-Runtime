# Thread scaling

BDNA's current TinyStories execution path is single-threaded. No BDNA
multi-thread scaling result exists. PyTorch was tested at 1, 2, 4, and 8
intra-op threads, inter-op threads fixed to one. The table below is the
original complete matrix for a 128-byte prompt and 32 cached decode calls.

| PyTorch threads | Prefill tokens/s | Decode tokens/s | First-token latency | Decode latency p50 | Decode latency SD |
|---:|---:|---:|---:|---:|---:|
| 1 | 11,989 | 374 | 11.19 ms | 2.672 ms | 0.442 ms |
| 2 | 17,271 | 375 | 7.37 ms | 2.664 ms | 0.534 ms |
| 4 | 20,097 | 358 | 6.27 ms | 2.796 ms | 0.528 ms |
| 8 | 5,465 | 109 | 24.06 ms | 9.134 ms | 33.088 ms |

Four threads gave the highest prefill throughput in this tested case; it did
not improve cached decode throughput. Eight threads were markedly slower and
highly variable. The 1/2/4-thread prefill samples also had 3.7%, 29.1%, and
16.0% relative standard deviation respectively, so even these small
differences should not be overinterpreted on this shared host.

![PyTorch thread scaling](assets/tinystories_thread_scaling.svg)

These measurements identify an observed scaling regression, not its root
cause. The host has four physical cores and eight logical threads, powersave
governor, active background processes, and swap use. No claims are made about
NUMA, memory bandwidth, or ideal production thread settings.
