# Helix Runtime 4.1 — Deployment Verification Report

**Date:** 2026-12-29  
**Host:** Fedora Linux 43, Docker Engine `29.9.3`, `kubectl v1.35.10`, `helm v3.21.0`, `PyYAML 6.0.3`

## 1. Status Matrix

| Target | Status | Evidence |
|---|---|---|
| Docker multi-stage build (`deployments/docker/Dockerfile`) | **PASS** | Built `helix-server:4.1-test` (`267 MB`) cleanly in `42.3 s` |
| Non-root container user | **PASS** | `docker run --rm --entrypoint id helix-server:4.1-test` → `uid=10001(helix) gid=10001 groups=10001` |
| Read-only root FS + `no-new-privileges` + resource limits | **PASS** | Verified live with `--read-only --security-opt no-new-privileges:true --memory=1g --cpus=4` (`409.1 MiB / 1 GiB`, `pids=4`) |
| Inside-container `HEALTHCHECK` (`curl-minimal`) | **PASS** | `docker exec ... curl -fsS http://127.0.0.1:8080/ready` → `{"status":"ready","model_id":"helix-qwen3","active":0}` |
| Scoped auth & real inference in container | **PASS** | `infer`→`/v1/admin/status` = `403`, `admin` = `200`, `metrics`→`/metrics` = `200`, `/v1/completions` `"2+2="` → `"4, 2+2=4, 2+"` (`372 ms`, `avx512-vnni`) |
| Graceful `SIGTERM` shutdown | **PASS** | `docker stop -t 5` → exit code `0`, structured `{"event":"shutdown"}` logged |
| Container restart & readiness recovery | **PASS** | `docker start` → `/ready` returned `{"status":"ready",...}` |
| Container log secret redaction | **PASS** | Verified `docker-infer`, `docker-admin`, `docker-metrics` absent from `docker logs` |
| Kubernetes YAML syntax & schema sanity | **PASS (static)** | `PyYAML safe_load_all`: 3 documents (`Deployment`, `Service`, `ConfigMap`), `runAsNonRoot: true`, `runAsUser: 10001` |
| Kubernetes live cluster deployment | **NOT TESTED** | No live Kubernetes cluster available on dev host |
| `kubeconform` / `kubeval` schema validation | **NOT TESTED** | Tools not installed locally |
| `systemd` service runtime install | **NOT TESTED** | Manifest present (`deployments/systemd/helix-server.service`), not installed on host |

## 2. Real Issues Found & Fixed During Live Docker Testing

1. **CMake unconditional targets (`CMakeLists.txt`):** `test_universal`, `bench_cv_processing`, `bench_cv_advanced`, `bench_cv_supremacy`, `bench_memory`, and `example_*` failed CMake configure when `BDNA_BUILD_TESTS=OFF` / `BDNA_BUILD_BENCHMARKS=OFF` inside minimal Docker build context. **Fixed:** added `BDNA_BUILD_EXAMPLES` option and guarded all non-runtime targets cleanly.
2. **Missing explicit `curl-minimal` (`deployments/docker/Dockerfile`):** Added `curl-minimal` alongside `pcre2` in the runtime stage so `HEALTHCHECK` is guaranteed to succeed.
3. **SELinux enforcing bind mounts on Fedora 43:** Mounting `models/qwen3-0.6b/model.gguf:/models/model.gguf:ro` failed with `Permission denied` inside the container under default SELinux confinement. Verified `:ro,z` and `--security-opt label=disable` both restore read access. **Updated:** `deployments/docker/docker-compose.yml` now uses `:ro,z` with an inline comment, plus optional `HELIX_ADMIN_KEYS`, `HELIX_METRICS_KEYS`, and `HELIX_CORS_ORIGIN` env pass-through.

## 3. Disk Cleanup

Temporary test image `helix-server:4.1-test` and Docker build cache were removed after verification (`/` free space remained `7.5 GiB`).

## 4. Exact Verification Notes

- Test image command: `docker build -f deployments/docker/Dockerfile -t helix-server:4.1-test .`
- Live run flags: `--read-only --security-opt no-new-privileges:true --security-opt label=disable --memory=1g --cpus=4 -p 127.0.0.1:18080:8080`
- Completion check latency: `372 ms` for `4` prompt tokens + `12` generated tokens (`avx512-vnni`)
- Static Kubernetes check: `yaml.safe_load_all("deployments/kubernetes/helix-server.yaml")` → `3` valid documents.
- **Note:** Valid YAML does not equal a verified production cluster deployment.
