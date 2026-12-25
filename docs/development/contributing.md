# Contributing guide

The full contribution rules are in the root
[CONTRIBUTING.md](../../CONTRIBUTING.md). This page is the short workflow.

## 1. Pick a small task

Start from [good first issues](../community/GOOD_FIRST_ISSUES.md) or the
roadmap in [BDNA_ARCHITECTURE_ROADMAP.md](../BDNA_ARCHITECTURE_ROADMAP.md).
For a large change, open an issue first.

## 2. Build and test before changing code

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

A fresh default build passes 14 tests. External model tests need pinned
fixtures.

## 3. Make the change

- Follow [coding standards](coding-standards.md).
- Preserve public APIs unless the change is required and documented.
- Add an explicit test for new behavior or bug fixes.
- Update docs and the inventory when status changes.

## 4. Open a pull request

Fill the pull request template. Include:

- what changed and why;
- compiler, OS, and exact CTest output;
- benchmark metadata if the change affects performance;
- what you could not verify.

## 5. Review

Maintainers review for correctness, scope, test evidence, and honest
documentation. Address review comments in new commits. Do not force-push over
review history unless asked.

## Documentation-only changes

Documentation pull requests are welcome. Keep claims tied to code, tests, or
measurements. If you find an unsupported claim, point it out or fix it without
inflating the project.
