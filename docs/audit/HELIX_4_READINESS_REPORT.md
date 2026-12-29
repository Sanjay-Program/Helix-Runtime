# Helix Runtime 4.0 — Readiness Report

**Date:** 2026-12-29  
**Branch / Base Commit:** `main` @ `30ddab8` *(all Helix 4.0 work is uncommitted; no commit, push, merge, or license change performed)*

## 1. Milestone Implementation Status

| Milestone | Status | Key Deliverables |
|---|---|---|
| **M0** Baseline & Governance | **PASS** | `SYSTEM_OVERVIEW.md`, `COMPONENT_BOUNDARIES.md`, `BUILD_AND_TEST.md`, `BENCHMARK_METHODOLOGY.md`, `BASELINE_REPORT.md` |
| **M1** Core Runtime Evolution | **PASS** | `include/helix/{version,model,runtime,server}.h` (`HELIX_ABI_VERSION=1`), `src/runtime/helix_runtime.c` (refcounted model unload, atomic cancel token, structured errors, backend descriptor table), `docs/api/C_API.md`, `tests/test_helix_api.c` |
| **M2** High-Concurrency Engine | **PASS (unit/integration)** | `src/scheduler/kv_paged.{h,c}` (tenant/req owner tags, zeroed on free, OOM backpressure), `src/scheduler/batch_scheduler.{h,c}` (bounded queue, fair round-robin, deadlines, cancellation), `tests/test_scheduler.c` |
| **M3** Helix Server (`helix-server`) | **PASS** | Pure C17 POSIX HTTP/1.1 + SSE server (`server/helix_server.c`) — `/health`, `/ready`, `/metrics`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/admin/status`; constant-time API-key auth, per-key rate limiting (`429`), body size limit (`413` with graceful drain), `gen_mu` turn isolation, `SIGTERM` shutdown, `docs/api/SERVER_API.md`, `tests/test_server.py` |
| **M4** Intel, AMD & ARM CPU Support | **PARTIAL** | Runtime CPUID+XCR0 (`x86_64`) & `getauxval(AT_HWCAP)` (`aarch64`) guards added; `docs/hardware/CPU_COMPATIBILITY.md`. Intel i3-1125G4 **verified**; AMD Zen & ARM64 NEON/SVE: **NOT TESTED** (no hardware) |
| **M5** Helix Control Center | **PASS (local static app)** | `control-center/{index.html,styles.css,app.js,README.md}` — connects strictly to live server APIs, session-only key in JS memory, zero fake demo metrics |
| **M6** Enterprise Deployment | **PASS (manifests written)** | `deployments/docker/{Dockerfile,docker-compose.yml}`, `deployments/systemd/helix-server.service`, `deployments/kubernetes/helix-server.yaml`, `docs/deployment/ENTERPRISE_DEPLOYMENT.md` *(cluster/container execution **NOT RUN** in this session)* |
| **M7** Observability & Reliability | **PARTIAL** | Prometheus `/metrics`, structured JSON stderr logs (no keys/prompts), `scripts/soak_test.py` (`12s` smoke soak **PASS**: `38` ok + `38` expected `404`, `419.5 MiB` RSS, `0` leaked blocks). **24-hour soak test: NOT RUN** on 8 GB dev laptop |

## 2. Verified Test Results (Zero Warnings on New Code)
- CMake Release build (`/tmp/bdna-baseline`): **PASS** (`libbdna.a`, `libbdna.so`, `helix`, `helix-server`)
- CTest: **PASS (`19/19`, `2.28 s`)** — includes always-on `CHECK()` tests for `helix_api` and `scheduler`
- Live `test_helix_api` (`Qwen3-0.6B`): **PASS** (`arch=x86_64`, `backend=avx512-vnni`, refcount guard & cancel verified)
- Live `test_scheduler`: **PASS** (`isolation=ok, zeroed_on_free=ok, fairness=ok, backpressure=ok, 200x_leak_free=ok`)
- Live `tests/test_server.py`: **PASS (`9/9` suites / `12` checks)** — health, ready, `401` auth, models, `400`/`404`/`413`, chat completion, SSE streaming, concurrent isolation, admin status (no key leak), Prometheus `/metrics`, `429` rate limit, graceful `SIGTERM` + clean logs
- Smoke soak (`scripts/soak_test.py --duration-sec 12`): **PASS** (`ok=38, expected_404=38, rss_mib=419.5, kv_used=0`)
- Robustness (`tests/test_helix31_robust.py`): **PASS (`9/9`)**
- Concurrency (`test_helix33_concurrency`): **PASS (`48/48`, `worst_diff = 0.0`, run in M0)**
- `24-hour soak`, `ASan`/`UBSan`/`TSan`, `valgrind`, `perf`, `Docker`/`Kubernetes` runtime execution, `AMD Zen`, `ARM64 NEON/SVE`: **NOT RUN / NOT TESTED**

## 3. Known Limitations & Remaining Gaps
1. **Shared single-model `gen_mu` in `helix-server`:** Guarantees zero cross-request KV leakage, while true multi-sequence batched GPU-free decode inside `qwen3.c` (mapping paged blocks directly into `attend_head_range`) is the next deep engine upgrade.
2. **Auth note:** `/v1/admin/status` currently checks any valid API key; separate admin vs inference key scopes should be added before multi-tenant production exposure.
3. **TLS:** Terminate TLS at a reverse proxy (Caddy/nginx/Kubernetes Ingress).
4. **Chat prompt JSON parser:** Minimal dependency-free parser handles standard OpenAI request shapes (`role`/`content`/`model`/`max_tokens`/`temperature`/`top_p`/`top_k`/`stream`); full RFC 8259 nested-object edge cases should move to a small audited C JSON parser before public internet exposure.
5. **Licensing & IP:** MIT (`Copyright (c) 2026 BehaviorDNA`) preserved untouched; written ownership confirmation (`BehaviorDNA` ↔ Sanjay Murugadoss) remains **OPEN**.

## 4. Hardware Actually Tested
- Intel Core i3-1125G4 (4C/8T, `7.4 GiB` RAM, Fedora Linux 43, GCC `15.3.1`).
- Models tested: `Qwen3-0.6B` (full inference + server + C ABI), `Qwen3-1.7B` & `Qwen3-4B` (M0 `--model-info`, Helix 3.4 benchmarks preserved).
