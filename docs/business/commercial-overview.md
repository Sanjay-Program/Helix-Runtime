# Commercial Overview

Helix Runtime is an experimental, MIT-licensed native C17 CPU inference runtime targeting quantized GGUF language models on x86-64 CPUs with portable scalar fallback.

## Target Value Proposition
- **Hardware vendors (CPU / edge SoC):** Compact, readable C17 kernel engine suitable for rapid ISA-specific optimization (AVX-512 VNNI today; NEON/DotProd/AMX/RVV on roadmap).
- **On-device AI & enterprise software teams:** Low-memory, zero-GPU local inference (`~430 MiB` RSS for `0.6B`, `~1.13 GiB` for `1.7B`, `~2.83 GiB` for `4B`) with permissive `MIT` / `BSD-3-Clause` runtime dependency footprint.

## Honest Stage Assessment
- **Verified:** Single-node Linux x86-64 CLI & C library inference on `Qwen3-0.6B`, `1.7B`, and `4B` (`Q4_K_M`).
- **Not claimed:** Production SLA, revenue, enterprise customer deployments, partnerships, GPU backends, or distributed serving.
