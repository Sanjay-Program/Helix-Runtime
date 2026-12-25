# Good first issue suggestions

These are realistic, scoped tasks. They are suggestions for GitHub issues; they
have not been filed automatically. Each names the files and a verification
step.

## Documentation

1. **Document `bdna_context_*` API with an example.**
   Files: `include/bdna_model.h`, `docs/guides/first-inference.md`.
   Verification: example compiles; text matches header signatures.
2. **Add a diagram for the safetensors loader error codes.**
   Files: `src/model/model.c`, `docs/architecture/model-loading.md`.
   Verification: code search confirms each status code.
3. **Tidy historical HELIX_* documents.**
   Add a clear banner at the top of `HELIX_MASTER_ROADMAP.md`,
   `HELIX_USER_GUIDE.md`, and `HELIX_WHITEPAPER.md` that they are design
   history and not current status. Verification: wording matches
   `docs/AUDIT_2026-12-25.md`.

## Build and portability

4. **Remove the duplicate `src/cv/image.c` entry in `CMakeLists.txt`.**
   Verification: fresh configure/build and `ctest` pass.
5. **Add a CMake option to disable `-ffast-math`.**
   Default preserves current behavior. Verification: build both ways and run
   the default tests; document the option.
6. **Align the Makefile with CMake if it remains supported.**
   Either remove global `-march=native` and `src/core/arena.c` from the
   Makefile or document why they differ. Verification: `make test` passes and
   docs are updated.
7. **Fix the unused parameter warning in `src/rl/rl_core.c`.**
   Keep the public signature. Verification: clean build with `-Wall -Wextra`
   shows no new warning.

## Tests

8. **Add explicit negative-shape tests for tensor creation.**
   First check whether the API returns `NULL` or asserts; do not introduce
   undefined behavior. Files: `tests/test_public_api.c`, `src/core/tensor.c`.
9. **Add a test for `bdna_strerror` unknown status codes.**
   Verification: test passes; document behavior for out-of-range values.
10. **Add a malformed BDQ8 header test.**
    Requires careful fixture construction. Follow `tests/test_safetensors.c`.
    Verification: loader rejects the file with an error code, no crash.
11. **Add a test that verifies two `bdna_context_t` objects do not share
    KV/logit state** using the synthetic model fixture. This is a larger
    task; discuss the design in an issue first.

## Python

12. **Document `BDNA_LIBRARY_PATH` fallback order and add an import smoke
    test.** Files: `python/bdna/__init__.py`, `docs/guides/python-integration.md`.
    Verification: test fails gracefully when the library is absent.

## Benchmarks

13. **Add a wrapper script that runs `ctest` and writes a small JSON summary**
    with compiler, CPU, commit, and test results. Verification: run it and
    check the JSON parses.
14. **Normalize the environment metadata recorded by benchmark scripts**
    (CPU, compiler, flags, commit) into one documented JSON schema.
    Verification: existing raw JSON still reads and new runs include all
    fields.

## Model runtime (advanced)

15. **Profile the serial prefill path and report per-operator instruction
    or time shares** on an available host. No code optimization yet; keep raw
    data and document the method.
16. **Add a held-out Q8 quality evaluation script** for the SmolLM tokenizer
    and prompts. Do not claim a general quality result from a small set.
