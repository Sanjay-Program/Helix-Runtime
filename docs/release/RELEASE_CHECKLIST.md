# Release checklist

Use this checklist before creating the first public tag or GitHub release.

## Before tagging

- [ ] Decide the public version. Recommended: `v0.1.0-experimental`.
- [ ] Align version metadata if the version changes:
  - `CMakeLists.txt` `project(... VERSION ...)`
  - `include/bdna.h` `BDNA_VERSION_*`
  - `src/core/tensor.c` `bdna_version()` string
  - `python/setup.py` `version`
  - `CITATION.cff` `version` and `date-released`
- [ ] Rotate the GitHub PAT from the old remote URL and reset the remote to a
      credential-free URL.
- [ ] Remove untracked build artifacts, binaries, `.o`, `.a`, `.so`, wheels,
      virtual environments, and test binaries from the release commit. They
      are ignored or untracked; do not add them.
- [ ] Confirm no model weights, tokens, or secrets are tracked:

  ```bash
  git ls-files | grep -Ei '\.(safetensors|gguf|bin|onnx)$|token|secret' || true
  ```

- [ ] Verify `LICENSE` is present and intentional (MIT).
- [ ] Update `CHANGELOG.md` with the release date and final entries.
- [ ] Review `docs/AUDIT_2026-12-25.md` and remaining limitations.

## Verification

- [ ] Fresh Release configure and build on Linux GCC.
- [ ] Fresh Release configure and build on Linux Clang.
- [ ] Default CTest passes with no unexpected skips:

  ```bash
  cmake -S . -B /tmp/bdna-release-build \
    -DCMAKE_BUILD_TYPE=Release \
    -DBDNA_BUILD_TESTS=ON \
    -DBDNA_BUILD_BENCHMARKS=ON
  cmake --build /tmp/bdna-release-build -j"$(nproc)"
  ctest --test-dir /tmp/bdna-release-build --output-on-failure
  ```

- [ ] If external fixtures are available, run the pinned TinyStories and
      SmolLM tests and record exact results.
- [ ] Run examples: `example_mlp`, `example_quantize`.
- [ ] Run at least `tests/test_summary`? No such target. Use the CTest list:
      `ctest --test-dir /tmp/bdna-release-build -N`.
- [ ] Run a sanitizer build if the toolchain supports it. Record failures;
      do not hide them.
- [ ] Trigger CI and confirm both GCC and Clang jobs pass. Do not claim CI
      passed before observing it.

## GitHub release preparation

- [ ] Apply the About description and topics from
      [docs/community/SEO.md](../community/SEO.md).
- [ ] Upload or verify the social preview image.
- [ ] Enable private vulnerability reporting.
- [ ] Copy final notes from `RELEASE_NOTES_v0.1.0-experimental.md`.
- [ ] Create the tag only after all checks pass.
- [ ] Attach the source archive and `environment.txt` from the release
      validation workflow.
- [ ] Do not upload model weights or third-party assets.
- [ ] Announce only the verified capabilities listed in
      `docs/community/LAUNCH.md`.

## After release

- [ ] Verify the README badge and links.
- [ ] Open tracking issues for the roadmap items and remaining limitations.
- [ ] Keep `benchmarks/results/` from the release run under a new unique
      directory for future comparisons.
