# Contributing to BDNA

Thank you for your interest. BDNA is an experimental native C inference
runtime. We value small, verifiable changes over large rewrites.

## Before you start

- Search existing issues and pull requests.
- Open an issue before a large change so the design and scope can be agreed.
- Read [docs/development/coding-standards.md](docs/development/coding-standards.md)
  and [docs/development/TESTING.md](docs/development/TESTING.md).
- Never commit model weights, credentials, or generated build artifacts.

## Bug reports

Include:

- BDNA commit hash.
- Operating system and kernel.
- Compiler and version, CMake version.
- Full CMake configure and build commands.
- Model name, pinned revision, and format if a model path is involved.
- Exact command to reproduce and the full error output.
- Expected and actual behavior.

Use the GitHub bug report template.

## Feature requests

Describe the problem, not only the desired API. Explain why it fits BDNA's
scope: native C, CPU-first, readable, testable. Features that need large new
dependencies, GPU hardware, or unverified model support need an issue and a
plan first.

## Pull requests

A pull request must:

1. Build with a clean Release configure and build on Linux with GCC or Clang.
2. Pass all CTest entries that run in the default build.
3. Add or update tests for changed behavior. Use explicit failure checks, not
   only `assert()`, because Release builds define `NDEBUG`.
4. Keep existing public APIs compatible unless the change is documented and
   justified.
5. Update documentation when behavior, commands, or limits change.
6. Avoid new dependencies unless clearly necessary. PCRE2 and pthreads are
   existing dependencies. Do not add a dependency without a license check.
7. Avoid unverified claims. "Tests pass" means you ran them and saw the output.

Keep pull requests focused. Do not mix a refactor, a feature, and a cleanup in
one large change unless they depend on each other.

## Coding style

- C17, 4-space indentation, LF line endings. See `.editorconfig`.
- Follow the existing brace and naming style in the file you edit.
- Check allocation results and return the existing `bdna_status_t` error codes.
- Use checked size arithmetic for file and tensor sizes.
- Avoid undefined behavior: alignment, signed overflow, null pointer checks.
- Do not add global `-march=native` or similar flags to generic code. Put
  ISA-specific code in isolated translation units or target-attributed
  functions with runtime checks.

## Testing requirements

Run:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

Report the compiler, OS, and exact test result. If you change a parser, add a
malformed-input test. If you change a numeric kernel, compare it with a scalar
reference. If you change model execution, run the pinned reference test when
the fixture is available.

## Benchmark contributions

- Use a Release build.
- State CPU, compiler, flags, OS, thread count, model, prompt, context, batch
  size, warm-up, and iteration count.
- Measure prefill and decode separately.
- Keep raw samples next to summaries.
- Do not overwrite historical results. Write to a new unique directory.
- Do not publish a cross-runtime comparison unless the same model, precision,
  and protocol were used for both runtimes.
- Do not claim a speedup without a measurement.

See [docs/guides/benchmarking.md](docs/guides/benchmarking.md).

## Documentation expectations

Documentation must match the code. If you add a header declaration, state
whether it is implemented, tested, or experimental. Markdown files use LF line
endings. Mermaid diagrams must name real files or components.

## Commit messages

Use a short imperative subject and explain why in the body. Example:

```text
Add malformed config test

Reject duplicate root keys so the parser cannot silently accept conflicting
model settings.
```

## License

By contributing, you agree that your contributions are licensed under the
repository's MIT License. See [LICENSE](LICENSE).

## Code of conduct

All participants must follow the [Code of Conduct](CODE_OF_CONDUCT.md).
