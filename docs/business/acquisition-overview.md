# Acquisition Overview

## Asset Summary
Helix Runtime is a single-author, clean-dependency C17 inference runtime (`https://github.com/Sanjay-Program/Helix-Runtime`) demonstrating competitive CPU throughput against a pinned `llama.cpp` reference build across `Qwen3-0.6B`, `1.7B`, and `4B` on an 8 GB Tiger Lake-LP laptop.

## Original vs Third-Party Components
- **Original code:** `56` C/H files covering GGUF parsing, quantization codecs, AVX2/VNNI/`p16` kernels, transformer runtime, tokenizer wrapper, CLI, and test/benchmark suites.
- **Linked runtime dependency:** System `libpcre2-8` (`BSD-3-Clause`).
- **Unlinked external reference:** `llama.cpp` (`009a11332`, MIT) used only for benchmarking and parity checks.

## Open Pre-Acquisition Items
1. Execute written copyright confirmation between `BehaviorDNA` (`LICENSE`) and Sanjay Murugadoss (`AUTHORS.md` / Git history).
2. Complete independent code-provenance & patent review on `src/gguf/`.
3. Run ASan/UBSan/TSan and fuzzing campaigns on GGUF/Safetensors parsers.
4. Confirm employer/university IP non-encumbrance (standard buyer diligence).
5. Migrate local Git remote away from embedded PAT and rotate token.

## Contact
`business@example.com` *(placeholder — replace with owner's verified email)* · GitHub: [@Sanjay-Program](https://github.com/Sanjay-Program)
