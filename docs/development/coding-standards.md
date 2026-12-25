# Coding standards

## C code

- C17. Keep headers self-contained and C++-compatible where they already use
  `extern "C"`.
- 4-space indentation, LF line endings, no tabs in C sources. See
  `.editorconfig`.
- Function names use the existing `bdna_` prefix for public symbols; private
  helpers use `static`.
- Public declarations go in `include/`. Add a declaration only when the
  implementation and a test exist or the declaration is clearly documented as
  experimental.
- Check all allocations and size arithmetic. Return `bdna_status_t` for
  fallible APIs.
- Do not silently truncate sizes. Use `size_t` and checked multiplication for
  file/header/tensor sizes.
- Free every allocation on error paths. Prefer one cleanup label in loaders.
- Avoid undefined behavior: no unaligned typed loads, no signed overflow, no
  null dereference, no out-of-bounds index.
- Use target attributes or isolated translation units for ISA-specific code.
  Guard with runtime feature detection. Never add global `-march=native` to
  the CMake generic build.

## Tests

- Prefer explicit checks (`if (!cond) { fail }`) over `assert()` for new tests
  so Release builds keep the checks. `-UNDEBUG` is a safety net, not a reason
  to rely on `assert`.
- Test both valid and invalid inputs.
- For numeric kernels, compare against a scalar reference and state tolerance.
- For parsers, test truncated, oversized, duplicate, and non-finite inputs.
- Keep tests deterministic. Do not download models in tests.
- Register new C tests in `CMakeLists.txt` and add the target to the
  `-UNDEBUG` list.
- Record external fixture tests so they skip or are omitted when assets are
  absent. Never report a skipped test as passed.

## Documentation

- Match the code. State the evidence level: implemented and tested, tested on
  one checkpoint, experimental, or not implemented.
- Include the exact host/compiler/flags when reporting measurements.
- Never call a stub an implementation.
- Use LF line endings. Use Mermaid diagrams only with real components.
- Update `docs/architecture/IMPLEMENTATION_INVENTORY.md` when a subsystem's
  status changes.

## Python

- Keep `argtypes`/`restype` current when C signatures change.
- Keep `ModelConfig`/`GenerationConfig` layouts synchronized with C and add a
  test if layout changes.
- Provide context-manager cleanup and clear errors for closed handles.

## Commits and pull requests

- One logical change per commit.
- Explain why in the commit body.
- Do not mix formatting-only changes with behavior changes.
- Do not commit build artifacts, model weights, or credentials.
