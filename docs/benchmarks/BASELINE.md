# Baseline

Date: 2026-11-28

## Environment

- Repository: `Sanjay-Program/Helix-Runtime`
- OS: Linux
- CPU: Intel 11th Gen i3-1125G4, 8 logical CPUs, AVX2/AVX-512 detected by flags
- Memory: 7.4 GiB RAM
- Compiler: GCC 16.2.0
- C standard: C17
- SIMD build flags: `-march=native -O3 -ffast-math`

## Build baseline

### CMake

Configure/build command:

```bash
cmake -S . -B /tmp/helix-cmake-baseline \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build /tmp/helix-cmake-baseline -j"$(nproc)"
ctest --test-dir /tmp/helix-cmake-baseline --output-on-failure
```

Result:

- Static library and shared library built.
- Core tests and benchmarks compiled.
- CTest baseline: 10/11 passed.
- `test_benchmark` failed due to its fixed `../weather_data.csv` lookup when CTest ran from `/tmp/helix-cmake-baseline`.
- The test has since been updated to try repository-local fixture locations.

### Make

Baseline command:

```bash
make test
```

Final result:

- Built successfully after adding missing memory, thread, and generated-kernel sources.
- Replaced implicit `alloca` use in TGN and CV with heap allocation.
- Added POSIX feature flags and repository-local shared-library runtime lookup.
- The six core Make tests pass: tensor, GEMM, graph, quantization, trees, and CV.

## Tests

Passed CTest baseline: tensor, memory, thread, GEMM, graph, quant, tree, CV, scikit, and unification.
The Phase 2 CMake baseline adds the native model lifecycle test and passes all 12 CTest entries.
The Make baseline also passes tensor, GEMM, graph, quantization, tree, CV, and native model tests.

Failed CTest baseline: benchmark fixture resolution.

## Reproduction notes

No measured kernel or end-to-end model performance is reported here. Existing benchmark scripts contain theoretical and framework comparison claims that must be replaced by isolated, reproducible, same-hardware measurements before publication.

## Phase 3 TinyStories CPU baseline

The separately recorded real-model inference measurements, exact checkpoint
revision/hash, repeated-run statistics, numerical parity results, and
methodology are in [RESULTS.md](RESULTS.md). Those measurements apply only to
that TinyStories model and the named host/compiler configuration; they do not
replace or validate this earlier general-runtime baseline.
