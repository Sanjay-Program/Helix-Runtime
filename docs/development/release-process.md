# Release Process & Semantic Versioning Policy

## Versioning Scheme
Helix Runtime uses **Semantic Versioning** (`MAJOR.MINOR.PATCH[-PRERELEASE]`):
- Current version: `0.1.0-experimental` (`CMakeLists.txt`: `VERSION 0.1.0`).
- Breaking C ABI changes increment `MAJOR` (or `MINOR` while `0.x`).
- Backwards-compatible features increment `MINOR`; fixes increment `PATCH`.

## Pre-Release Checklist (Do Not Publish Without Approval)
1. Confirm working tree is clean and on the intended release branch.
2. Run `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4`.
3. Run `ctest --test-dir build --output-on-failure --parallel 1` (`17/17` pass).
4. Run `python3 tests/test_helix31_robust.py` and `python3 tests/test_helix33_concurrency.py` when model fixture is present.
5. Run `python3 scripts/audit_release.py` and verify exit code `0` (or review warnings).
6. Verify `LICENSE`, `NOTICE`, `COPYRIGHT`, `THIRD_PARTY_NOTICES.md`, `docs/legal/SBOM.spdx.json` match the release commit.
7. Generate SHA-256 checksums for built artifacts and draft release notes from `CHANGELOG.md`.
8. Obtain explicit maintainer approval before tagging or publishing a GitHub release.
