# Runtime Safety & Security Audit

## Verified Protections
- **GGUF parsing ([gguf.c](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/src/gguf/gguf.c)):** Validates magic, version (v2/v3), metadata types, array bounds, duplicate tensor names, alignment, tensor offsets, file bounds, and integer overflow before mapping/exposing pointers. Covered by [test_gguf.c](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/tests/test_gguf.c).
- **CPU feature gating ([detect.c](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/src/simd/detect.c)):** Uses CPUID leaf `7,0` gated by OS `XGETBV(0)` XCR0 bits (`(xcr0 & 0xe6) == 0xe6`) before enabling AVX-512 / VNNI paths. Explicit unsupported `--kernel` requests fail cleanly instead of silently executing invalid instructions or silently falling back.
- **KV-cache & context bounds:** Fixed allocation at load time; `pos` validated against `active_context_length` before every forward/prefill call.
- **Numerical overflow protection:** `silu_safe()` prevents `expf(-g)` overflow to `NaN` under `-ffast-math` (caught on Qwen3-0.6B layer 27 where `|hb| ≈ 248`).
- **Memory budget guard:** `--memory-limit-mb` rejects loads whose estimated `model + KV + scratch` footprint exceeds the configured limit.
- **Thread synchronization:** Persistent pthread pool uses Dekker `memory_order_seq_cst` ordering on `n_sleeping` and `gen` to prevent lost wakeups.

## Known Audit Gaps (Honest Status)
- **Host tooling limitation:** `libasan`, `libubsan`, `libtsan`, `valgrind`, and `perf` are not currently installed on this Fedora 43 laptop. Sanitizer and TSan runs must be executed in CI or a container/host with those packages installed.
- **No continuous fuzzing corpus yet:** LibFuzzer/AFL++ harness for `bdna_gguf_open` and tokenizer inputs is planned.
- **Non-root RAPL access:** `/sys/class/powercap/intel-rapl:0/energy_uj` returns `Permission denied` for unprivileged users on this kernel, so hardware energy-per-token cannot be measured without elevated privileges.
- **Optional repacking budget check:** Online weight repacking (`--repack`) must account for its anonymous buffer size inside `--memory-limit-mb`.
