# Technical Due Diligence Checklist

| Area | Current Evidence | Status |
|---|---|---|
| Build reproducibility | CMake 3.16+ C17, GCC & Clang CI matrix | PASS |
| Unit & regression tests | `17/17` CTests, `9/9` robustness checks | PASS |
| Concurrency invariance | `48/48` irregular token counts (`worst_diff = 0.0`) | PASS |
| Multi-model execution | `Qwen3-0.6B`, `1.7B`, `4B` (`Q4_K_M`) verified | PASS |
| Raw benchmark transparency | Versioned JSONs with CPU freq, temps, SHA-256 | PASS |
| Numerical parity vs `llama.cpp` | `91/100` (`0.6B`), `785/785` (`1.7B`, `4B`, `top5=5/5`) | PASS |
| Dependency hygiene | Only `libpcre2-8` (`BSD-3-Clause`), zero vendored C trees | PASS |
| Fuzzing & sanitizer runs | Not installed locally; CodeQL workflow added | PARTIAL |
| Ownership confirmation | `BehaviorDNA` vs Sanjay Murugadoss open | PARTIAL |
| Non-x86 / Windows / macOS testing | Linux x86-64 only | NOT VERIFIED |
| `Qwen3-8B` / `Qwen2.5` weight testing | Skipped / structural only | NOT VERIFIED |
| Production HTTP serving / GPU | Not implemented | NOT IMPLEMENTED |
