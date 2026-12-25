# Debugging

## Build with symbols

```bash
cmake -S . -B build-debug \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=OFF
cmake --build build-debug -j"$(nproc)"
```

Debug builds add `-g -O0 -fsanitize=address` in the current CMake config. If
your toolchain cannot find the ASan runtime (as on the 2026-12-25 audit host),
use a custom build type or override `CMAKE_C_FLAGS_DEBUG` without
`-fsanitize=address` for a symbols-only build. Do not confuse a failed
sanitizer link with a code failure.

## Run one test

```bash
ctest --test-dir build -R public_api --output-on-failure
# or run directly
./build/test_public_api
```

`ctest -N` lists the tests registered in that build tree. External fixture
tests only appear when their CMake variables are set.

## Memory and undefined behavior

- Full ASan: Debug build, run with `ASAN_OPTIONS=detect_leaks=1`.
- Targeted UBSan: configure a separate tree with
  `-DCMAKE_C_FLAGS="-fsanitize=undefined -fno-sanitize-recover=all"` and
  matching linker flags.
- Historical ASan findings (still open unless fixed): leaks in `memory` and
  `unification`, out-of-bounds read at `src/tree/gbdt.c:32` in `test_benchmark`,
  and Python ASan preload integration. See
  [TESTING.md](TESTING.md) and [TECHNICAL_DEBT.md](../architecture/TECHNICAL_DEBT.md).
- `valgrind --leak-check=full ./build/test_model` is useful for the default C
  tests on Linux.

## Model loader diagnostics

Use the extended loaders that accept an error buffer:

```c
char error[192];
bdna_status_t s = bdna_native_model_load_safetensors_ex(
    path, &config, &model, error, sizeof(error));
if (s != BDNA_OK) {
    fprintf(stderr, "%s: %s\n", bdna_strerror(s), error);
}
```

Check:

- exact checkpoint revision and SHA-256;
- `bdna_model_config_validate` return code;
- configured `memory_limit_bytes`;
- architecture and `weight_format` strings;
- tokenizer JSON compatibility.

## Profiling

- `perf stat` or `perf record` for CPU profiles; exact available counters
  depend on the host.
- Callgrind was used in Phase 4 for instruction attribution. See
  `benchmarks/results/phase1_cpu_audit_20261201/callgrind_inference.log`.
- `phase3_memory_probe` prints process RSS/PSS/anonymous/file memory and
  model-owned allocation categories on Linux.

## Common failure patterns

| Failure | First check |
|---|---|
| `AddressSanitizer: CHECK failed` | Toolchain/runtime mismatch, not necessarily a code bug; inspect the link message |
| Model load returns `BDNA_ERR_CORRUPT` | Header, tensor names, shapes, finite values, pinned revision |
| Test assertions disappear in Release | Test must use explicit checks; CMake adds `-UNDEBUG` only to test targets |
| Python cannot load library | `BDNA_LIBRARY_PATH`, matching commit, architecture |
| `public_api` fails on SIMD test | Compare `bdna_simd_name` and `bdna_simd_active_name` on that host |
