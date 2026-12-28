# Acquisition & Commercial Brief — Helix Runtime

## One-Page Technical Summary

**Project:** Helix Runtime (`https://github.com/Sanjay-Program/Helix-Runtime`)  
**Category:** Native C17 CPU Inference Runtime for Quantized LLMs  
**Creator / Sole Commit Author:** Sanjay Murugadoss (`@Sanjay-Program`)  
**Current License:** MIT (`Copyright (c) 2026 BehaviorDNA`)  
**Status:** Experimental (`v0.1.0-experimental`, Helix 3.4 architecture)

### Problem Solved
Executing quantized LLMs (`Q4_K_M` GGUF) efficiently on CPU-only laptops, edge devices, and low-RAM servers without GPU dependencies, bloated frameworks, or heavy external runtime libraries.

### Differentiating Technical Assets
- **Zero-framework C17 core (`56` C/H files):** Only runtime dependency is system `libpcre2-8` (`BSD-3-Clause`), `pthread`, and `libm`. Zero bundled third-party C source trees; `llama.cpp`/GGML are **never linked**.
- **`p16` 16-row interleaved broadcast-`VPDPBUSD` engine:** Cacheline-aligned `Q4_K`/`Q6_K` panels (`+5.56%` / `+0.95%` overhead) with streamed 32-panel chunking and `madvise(MADV_DONTNEED)` source-page release.
- **Dynamic KV-cache & OS `MemAvailable` guard:** Starts at `min(ctx, 256)` tokens and doubles up to `ctx_max`, with tied-embedding `output_p16` safety.
- **Lossless adaptive n-gram speculative decoding:** Zero extra model RAM, exact greedy token equivalence.

### Verified Evidence (`Intel Core i3-1125G4`, `7.4 GiB` RAM, `Q4_K_M`, `f16` KV vs `llama-bench` `009a11332`)
- **`Qwen3-0.6B`:** `4T` `pp128` **`370.34`** vs `180.98` (**`2.05×`**), `tg64` **`47.06`** vs `38.70` (**`1.22×`**), `436.8 MiB` peak RSS; `91/100` top-1 parity (`cos = 0.9980`).
- **`Qwen3-1.7B`:** `4T` `pp128` **`145.96`** vs `81.60` (**`1.79×`**), `tg32` **`18.26`** vs `16.77` (**`1.09×`**), `1133.5 MiB` peak RSS; `785/785` parity (`cos = 0.9938`).
- **`Qwen3-4B` (tied):** `4T` `pp28` **`43.24`** vs `28.39` (**`1.52×`**), `tg32` **`8.34`** vs `7.54` (**`1.11×`**), `2825.8 MiB` peak RSS; `785/785` parity (`top5 = 5/5`).
- **Adaptive Speculative (`0.6B`, `4T`, exact greedy):** up to **`2.48×`** (`88.12 tok/s` on `structured_json`).

*Note:* Results are hardware-specific (`1.40–2.00 GHz` Tiger Lake-LP). No universal superiority, enterprise adoption, partnerships, or revenue are claimed.

### Possible Commercial / Acquisition Structures
- Commercial dual-licensing or custom kernel engineering engagements (ARM SME/NEON, Intel AMX/AVX-512, AMD AVX-512, edge SoCs).
- Technology acquisition / asset purchase of original IP & future development roadmap (subject to legal due diligence — see [docs/legal/IP_OWNERSHIP.md](docs/legal/IP_OWNERSHIP.md)).
- Technical handover, onboarding, and dedicated runtime engineering.

### Contact
For serious technical due diligence, licensing, or acquisition enquiries:  
`business@example.com` *(placeholder — configure owner's verified business email)* · GitHub: [@Sanjay-Program](https://github.com/Sanjay-Program)

See [docs/business/acquisition-overview.md](docs/business/acquisition-overview.md) and [docs/business/technical-due-diligence.md](docs/business/technical-due-diligence.md).
