# Building

## CMake (primary)

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

Targets:

- `bdna_static` → `libbdna.a`
- `bdna_shared` → `libbdna.so`
- `test_*` executables for CTest
- `bench_*`, `phase3_memory_probe` when benchmarks are enabled
- `example_mlp`, `example_quantize`, `example_pipeline`

### Options

| Option | Default | Meaning |
|---|---|---|
| `BDNA_BUILD_TESTS` | ON | Register the CTest suite |
| `BDNA_BUILD_BENCHMARKS` | ON | Build benchmark executables |
| `BDNA_BUILD_PYTHON` | OFF | Declared but not used by CMake |
| `BDNA_USE_OPENMP` | OFF | Add OpenMP flags and link OpenMP |
| `BDNA_USE_CUDA` | OFF | Declared; no CUDA backend |
| `BDNA_USE_METAL` | OFF | Declared; no Metal backend |
| `BDNA_TINYSTORIES_MODEL` | empty | Path to external TinyStories Safetensors |
| `BDNA_TINYSTORIES_REFERENCE_DIR` | empty | Pinned reference `gpt.py` directory |
| `BDNA_LLAMA_MODEL` | empty | Path to external SmolLM Safetensors |
| `BDNA_LLAMA_CONFIG` | empty | Path to model `config.json` |
| `BDNA_LLAMA_REFERENCE_DIR` | empty | Reference tokenizer directory |

`BDNA_LLAMA_MODEL`, `BDNA_LLAMA_CONFIG`, and `BDNA_LLAMA_REFERENCE_DIR` must
be set together.

### Compiler flags

Base: `-Wall -Wextra -O3 -fPIC -ffast-math`.
Release: adds `-O3 -DNDEBUG -ffast-math -funroll-loops -fomit-frame-pointer`.
Debug: adds `-g -O0 -fsanitize=address`.
AVX2 translation units on x86-64 GNU/Clang: `-mavx2 -mfma`.
Tests on GNU/Clang: `-UNDEBUG` to keep assertions active.

### External model fixture

TinyStories:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_TINYSTORIES_MODEL=/path/to/model.safetensors \
  -DBDNA_TINYSTORIES_REFERENCE_DIR=/path/to/pinned/model/repo
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

SmolLM:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_LLAMA_MODEL=/path/to/model.safetensors \
  -DBDNA_LLAMA_CONFIG=/path/to/config.json \
  -DBDNA_LLAMA_REFERENCE_DIR=/path/to/tokenizer/dir
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

## Make (secondary)

```bash
make test
```

The Makefile builds the core library and runs eight C test files. It applies
`-march=native` on x86-64 and compiles `src/core/arena.c`, which the CMake
build does not include. Treat CMake as the authoritative build.

## Examples

```bash
./build/example_mlp
./build/example_quantize
./build/example_pipeline
```

## Clean rebuild

```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```
