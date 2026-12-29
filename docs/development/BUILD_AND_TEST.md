# Build & Test Guide (Helix Runtime 4.0 M0)

## Prerequisites (Fedora / RHEL & Debian / Ubuntu)
- C17 compiler (`gcc` 15.3.1 or `clang`), CMake 3.16+, `pthread`, `libm`.
- PCRE2 8-bit dev package: `pcre2-devel` (Fedora/RHEL) or `libpcre2-dev` (Debian/Ubuntu).
- Optional for Python tests/benchmarks: Python 3.x.

## Resource-Aware Out-of-Tree Build (Recommended on 8 GB / Low-Disk Hosts)
Using `/tmp/bdna-baseline` (`tmpfs`) avoids writing build artifacts to a nearly full root filesystem:

```bash
cmake -S . -B /tmp/bdna-baseline \
  -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON \
  -DBDNA_BUILD_BENCHMARKS=ON
cmake --build /tmp/bdna-baseline -j2
```

For a persistent build on hosts with ample disk:
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j4
```

## Verification Commands
```bash
# 1. Core CTests (17/17, no model download required)
ctest --test-dir /tmp/bdna-baseline --output-on-failure --parallel 1

# 2. Robustness suite (9/9, requires models/qwen3-0.6b/model.gguf)
python3 tests/test_helix31_robust.py

# 3. Irregular concurrency & long-context suite (48/48 + tiles + ctx=512..4096)
python3 tests/test_helix33_concurrency.py

# 4. Model metadata & OS MemAvailable feasibility
/tmp/bdna-baseline/helix --model-info models/qwen3-0.6b/model.gguf
/tmp/bdna-baseline/helix --model-info models/qwen3-1.7b/model.gguf
/tmp/bdna-baseline/helix --model-info models/qwen3-4b/model.gguf

# 5. IP, license, SBOM, secret, and Markdown link audit
python3 scripts/audit_release.py
```

## Notes on Unavailable Local Tools
On the reference Fedora 43 audit laptop, `valgrind`, `perf`, `clang-tidy`, `cppcheck`, `libasan`, `libubsan`, `libtsan`, `syft`, and `spdx-tools` are **not installed**. Static analysis and CodeQL are configured in `.github/workflows/`.
