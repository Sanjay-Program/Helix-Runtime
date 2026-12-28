# Threat Model — Helix Runtime

## Scope & Trust Boundaries
Helix Runtime is a **local CLI and C library** for CPU inference. It exposes **no network listener, HTTP API, authentication layer, or multi-tenant isolation**.

Primary untrusted input boundary: **user-supplied model files** (`.gguf`, `.safetensors`, `.bdm1`, `.bdq8`), tokenizer metadata, and CLI arguments.

## Threats & Mitigations

| Threat | Mitigation in Source | Residual Risk |
|---|---|---|
| Crafted GGUF header / integer overflow in tensor offset/size | Checked arithmetic, alignment & bounds validation in `src/gguf/gguf.c`; tested via `tests/test_gguf.c` and `tests/test_helix31_robust.py` | No sustained libFuzzer/AFL campaign yet |
| Malformed Safetensors / NaN weights | Strict header/offset/shape/finite checks (`tests/test_safetensors.c`) | Same fuzzing caveat |
| OOM / swap exhaustion on 8 GB hosts | `--memory-limit-mb`, OS `MemAvailable` repack guard, dynamic KV-cache doubling, `--no-repack` fallback | Caller can still supply large `ctx_size` without `--memory-limit-mb` |
| Unsupported SIMD instruction (`SIGILL`) | Runtime CPUID + OS XCR0 checks; AVX2/VNNI compiled in isolated translation units | Untested on pre-AVX2 or ARM hardware |
| Thread-pool races / tail bugs | Explicit per-worker `qwen3_warg_t`, Dekker wakeup protocol, `48/48` irregular-token invariance test | TSan not installed on local dev host |
| Embedded secrets in Git remotes | Detected & flagged in audit report; tracked source scan clean | Local `.git/config` credential requires manual rotation by owner |

See [SECURITY.md](../../SECURITY.md) for responsible disclosure instructions.
