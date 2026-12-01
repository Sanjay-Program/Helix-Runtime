# Building

## CMake

```bash
cmake -S . -B build -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

## Optional pretrained-model adapter

The TinyStories adapter needs an external model directory; weights are not
stored in this repository. Fetch the exact revision documented in the
[compatibility report](../architecture/MODEL_COMPATIBILITY.md), and keep its
`model.safetensors` and pinned `gpt.py` outside the worktree.

```bash
cmake -S . -B build \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=ON \
  -DBDNA_TINYSTORIES_MODEL=/path/to/model.safetensors \
  -DBDNA_TINYSTORIES_REFERENCE_DIR=/path/to/pinned/model/repository
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

The independent parity test uses Python, CPU PyTorch, and `safetensors`;
these are optional test dependencies, not runtime dependencies. If either
reference package is missing, CTest marks the reference test skipped. The
native C model test and Python `ctypes` API test do not require PyTorch.

To run the native CPU benchmark, build with `BDNA_BUILD_BENCHMARKS=ON` and use:

```bash
./build/bench_external_model /path/to/model.safetensors "Once upon a time" 32
```

The command reports repeated load/prefill/first-token/decode measurements and
peak process RSS for the selected prompt. Keep model assets outside the
repository and report the host/compiler/flags when publishing results.

## Make

```bash
make test
```

The Make test target sets `LD_LIBRARY_PATH` for repository-local shared-library loading.
