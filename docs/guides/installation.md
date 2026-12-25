# Installation

BDNA is built from source. There is no binary package or PyPI release at this
time.

## Requirements

| Requirement | Notes |
|---|---|
| C17 compiler | GCC or Clang tested on Linux x86-64 |
| CMake | 3.16 or newer |
| PCRE2 8-bit development files | Required at configure time for the Hugging Face tokenizer path |
| pthreads and libm | Standard on Linux |
| Python 3 (optional) | For tests, examples, and the `ctypes` binding |
| NumPy, PyTorch, `safetensors`, Transformers (optional) | Only for reference parity tests |

## Install system packages

Debian / Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libpcre2-dev python3 python3-venv
```

Fedora / RHEL:

```bash
sudo dnf install -y gcc gcc-c++ cmake pcre2-devel python3
```

Arch:

```bash
sudo pacman -S --needed base-devel cmake pcre2 python
```

macOS and Windows are not tested. POSIX threads, `/proc`-based memory probes,
and some compiler flags are Linux/Unix oriented.

## Python bindings

The Python package is a `ctypes` wrapper around the built shared library. It
does not compile a C extension module at import time.

```bash
# From the repository root
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBDNA_BUILD_TESTS=OFF
cmake --build build --target bdna_shared -j"$(nproc)"
export BDNA_LIBRARY_PATH="$PWD/build/libbdna.so"
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python3 -c "import bdna; print(bdna.__all__[:5])"
```

`python/setup.py` also exists for installing the wrapper, but it invokes CMake
and expects the repository layout. Prefer `PYTHONPATH` plus
`BDNA_LIBRARY_PATH` for development.

## Model files

Model weights are not included in this repository and are not downloaded by
any build or test. Keep checkpoints outside the worktree. See
[First inference](first-inference.md) and
[Model compatibility](../architecture/MODEL_COMPATIBILITY.md) for the pinned
revisions and SHA-256 hashes.

## Verify the installation

```bash
ctest --test-dir build --output-on-failure
```

A fresh default Release build runs 14 tests after the public API test was
added. External fixture tests are only registered when their CMake paths are
configured.
