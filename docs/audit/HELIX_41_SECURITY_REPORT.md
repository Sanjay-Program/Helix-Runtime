# Helix Runtime 4.1 — Security Hardening Report

**Date:** 2026-12-29  
**Scope:** `server/helix_server.c`, `include/helix/server.h`, `control-center/`, `tests/test_server.py`

## 1. Summary

| Control | Status | Evidence |
|---|---|---|
| Scoped API keys (`infer`, `metrics`, `admin`) | **PASS** | `tests/test_server.py`: `401` missing/wrong key, `403` infer key on `/v1/admin/status` and `/metrics`, `200` on matching scope |
| Constant-time key comparison (`ct_eq`) | **PASS** | Full-length XOR accumulation in `server/helix_server.c` without early return on mismatch |
| No default wildcard CORS | **PASS** | Default emits no `Access-Control-Allow-Origin`; opt-in via `--cors-origin` / `HELIX_CORS_ORIGIN` |
| `X-Content-Type-Options: nosniff` | **PASS** | Verified on `/health` and API responses in `tests/test_server.py` |
| Strict `Content-Length` parsing | **PASS** | Rejects non-digit, negative, and `ERANGE` overflow headers with `400` |
| Request body size cap (`413`) | **PASS** | Graceful `SHUT_WR` + non-blocking drain verified without TCP `RST` |
| Path traversal & control-char rejection | **PASS** | `has_ctrl_or_traversal` rejects `..` and ASCII control characters with `400` |
| Per-key rate limiting (`429`) | **PASS** | Verified in `tests/test_server.py` |
| Secret & prompt log redaction | **PASS** | Verified on `stderr` logs across native `tests/test_server.py` and live Docker test (`docker-infer`, `docker-admin`, `docker-metrics` absent) |
| Frontend secret hygiene | **PASS** | `control-center/app.js` holds keys in session JS memory only; zero embedded secrets |
| Non-root container execution | **PASS** | Verified live Docker container `uid=10001(helix) gid=10001 groups=10001` with `--read-only --security-opt no-new-privileges:true` |
| Key rotation without restart | **PARTIAL** | Keys are configurable via CLI/env vars; hot reload requires restart |
| Native TLS termination | **NOT TESTED** | Not built into `helix-server`; terminate TLS at reverse proxy / Kubernetes Ingress |
| Full RFC 8259 JSON parser | **PARTIAL** | Minimal dependency-free parser handles standard OpenAI request shapes; arbitrary nested-object edge cases should move to an audited C parser |
| External penetration test / fuzzing | **NOT TESTED** | Not executed in this session |
| ASan / UBSan / TSan | **NOT TESTED** | Sanitizer runtimes and `valgrind` are not installed on this Fedora 43 dev host |

## 2. Scoped Authorization Matrix

| Endpoint | Unauthenticated | `infer` key | `metrics` key | `admin` key |
|---|---|---|---|---|
| `GET /health`, `GET /ready` | `200` | `200` | `200` | `200` |
| `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` | `401` | `200` | `403` | `200` |
| `GET /metrics` | `401` | `403` | `200` | `200` |
| `GET /v1/admin/status` | `401` | `403` | `403` | `200` |

## 3. Configuration

- `HELIX_API_KEYS` / `--api-keys`: comma-separated inference keys
- `HELIX_METRICS_KEYS` / `--metrics-keys`: comma-separated Prometheus scrape keys
- `HELIX_ADMIN_KEYS` / `--admin-keys`: comma-separated admin telemetry keys
- `HELIX_CORS_ORIGIN` / `--cors-origin`: explicit allowed origin (empty/omitted by default)

## 4. Open Security Findings

1. **TLS termination:** Must run behind Caddy, nginx, Envoy, or Kubernetes Ingress for encrypted transport.
2. **Dynamic key rotation:** Currently requires process restart (zero-downtime rotation planned via SIGHUP / control plane).
3. **JSON parser hardening & fuzzing:** Replace minimal key-value JSON scanner with an audited strict RFC 8259 parser and fuzz with libFuzzer/AFL++ before public internet exposure.
4. **Sanitizer CI coverage:** Add Linux CI jobs running `-fsanitize=address,undefined` and `-fsanitize=thread` (not available locally).
5. **Distributed rate limiting:** Current token-bucket limiter is per-process in-memory; multi-replica deployments need an edge/gateway limiter.
