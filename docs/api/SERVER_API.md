# Helix Server API Reference (`helix-server`)

Standalone C17 HTTP/1.1 + SSE server (`server/helix_server.c`) speaking strictly through `include/helix/*.h`.

## Endpoints
| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness JSON (`status`, `version`) |
| `GET` | `/ready` | Public | Readiness JSON (`model_id`, `active`, `503` if unloaded) |
| `GET` | `/metrics` | Public | Prometheus text format (`helix_*` counters, gauges, histograms) |
| `GET` | `/v1/models` | Bearer* | OpenAI-compatible loaded model listing |
| `POST` | `/v1/chat/completions` | Bearer* | OpenAI chat completions (JSON + `"stream": true` SSE) |
| `POST` | `/v1/completions` | Bearer* | OpenAI text completions (JSON + `"stream": true` SSE) |
| `GET` | `/v1/admin/status` | Bearer* | Live telemetry JSON for Control Center (no keys/prompts exposed) |

*\*Required whenever `HELIX_API_KEYS` or `--api-keys` is set (`401` on missing/invalid key; constant-time compare).*

## Security Defaults
- Binds to `127.0.0.1:8080` by default. Terminate TLS via reverse proxy (Caddy/nginx/Ingress) in production.
- Max request body: `256 KiB` (`413`). Per-key rate limiting (`429`). Bounded queue (`503`).
- Structured JSON logs to `stderr` **never** log `Authorization` headers, API keys, or prompt text.
- Tested end-to-end by `tests/test_server.py`.
