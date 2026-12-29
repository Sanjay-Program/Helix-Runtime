# Helix Runtime 4.2 — Validation Report

**Date:** 2026-12-29  
**Version:** `4.2.0-alpha.1` (`HELIX_ABI_VERSION=1`)  
**Base Commit:** `main` @ `41a3f35` *(uncommitted working tree; no commit, push, merge, tag, or release performed)*  
**Host:** Intel Core i3-1125G4 (4C/8T, `7.4 GiB` RAM, Fedora Linux 43, GCC `15.3.1`, Python `openai 2.53.0`)

## 1. Feature & Verification Matrix

| Area | Status | Evidence |
|---|---|---|
| CMake Release build (`-j2`, zero warnings) | **PASS** | Built `libbdna.a`, `libbdna.so`, `helix`, `helix-server` cleanly after fixing `server.h` comment & `helix_registry.c` buffer size |
| CTest suite (`21/21`) | **PASS** | All `21/21` passed (`2.42 s`), including new `registry` and `model_mgr` unit tests |
| Helix 4.1 server regression (`tests/test_server.py`) | **PASS** | `9/9` suites passed (`P50=995 ms`, `P95=1523 ms`, `rss=424.7 MiB`) |
| Model registry (`src/platform/helix_registry.{h,c}`) | **PASS** | Pure C17 SHA-256 (FIPS 180-4), versioned manifests/config, GGUF validation, safe names, content-addressed blob dedup, catalog guards |
| Resumable pull & SHA-256 verification | **PASS** | Catalog dedup hit verified + HTTP test server SHA-256 mismatch rejected cleanly (partial download resume uses `curl -C -` via `execvp`) |
| Model manager lifecycle (`src/platform/helix_model_mgr.{h,c}`) | **PASS** | Explicit `UNLOADED`/`LOADING`/`READY`/`BUSY`/`UNLOADING`/`ERROR` states, waiter condvar, idle keep-alive reaper, memory limit admission |
| Persistent daemon (`helix-server --daemon`) | **PASS** | `flock` duplicate prevention (`exit 2`), clear `EADDRINUSE` error, PID cleanup, graceful `SIGTERM`, zero prompt/path leakage |
| Ollama-compatible `/api/*` endpoints | **PASS** | `/api/version`, `/api/tags`, `/api/show`, `/api/ps`, `/api/generate`, `/api/chat`, `/api/stop`, `/api/delete` (`409` when loaded), `/api/create`, `/api/pull` |
| OpenAI-compatible `/v1/*` endpoints | **PASS** | `/v1/models`, `/v1/completions` (incl. `stop` seq), `/v1/chat/completions` (non-stream + SSE stream) |
| Real Python OpenAI SDK (`openai 2.53.0`) | **PASS** | 1st call (auto-load + inference): `999.3 ms` (`'2 + 2 = 4.'`, `load=544 ms`, `rss=424.4 MiB`); 2nd call (stream + reused model): `321.2 ms` (`'The capital of France is **Paris**.'`, `reuses=1`) |
| Interactive multi-turn `helix run qwen3:0.6b` | **PASS** | Preserved `PINEAPPLE` across turns; `/help`, `/info`, `/save`, `/clear`, `/exit` all verified |
| Linux user-space installer/uninstaller & systemd unit | **PASS (written)** | `scripts/install.sh`, `scripts/uninstall.sh`, `deployments/systemd/helixd.service` created (not executed against user `~/.local` automatically) |
| Release audit (`scripts/audit_release.py`) | **PASS** | `pass=7 warn=1 fail=0` (`SPDX-2.3`, 0 tracked models/secrets, 0 broken links) |
| Actual multi-sequence continuous batching | **NOT IMPLEMENTED** | Deliberately serialized via `gen_mu` to guarantee zero cross-request KV contamination; planned as **Helix 4.3** |
| Live `huggingface.co` network download of new weights | **NOT TESTED** | Local verified `Qwen3-0.6B` blob used; no large model downloaded without approval |
| JavaScript OpenAI SDK / React / FastAPI live clients | **NOT TESTED** | Not run in this session (same `/v1/*` contract verified via Python `openai 2.53.0`) |
| `systemctl --user` activation | **NOT TESTED** | Unit file written cleanly, not installed into host systemd |
| ASan / UBSan / TSan / `valgrind` | **NOT TESTED** | Not installed on Fedora 43 dev host |

## 2. Measured Helix 4.2 Metrics (`tests/test_helix42_e2e.py`)

- **Model:** `qwen3:0.6b` (`Qwen3-0.6B-Q4_K_M`, 4 threads, `ctx=1024`, `avx512-vnni`)
- **Model load time:** `544 ms`
- **RSS while resident:** `424.4 MiB`
- **1st OpenAI SDK call (cold auto-load + completion):** `999.3 ms`
- **2nd OpenAI SDK call (warm reused model, SSE stream):** `321.2 ms` (`total_reuses=1`)
- **E2E suite result:** `11/11 PASS` (`23 s` total)

## 3. Known Limitations

1. **Single-model `gen_mu` serialization:** Persistent hosting and model reuse are complete; true continuous batching inside `src/gguf/qwen3.c` (mapping `kv_paged.c` block tables into attention kernels) remains the Helix 4.3 milestone.
2. **Minimal JSON parser:** Handles standard OpenAI and Ollama payloads; migrate to an audited RFC 8259 parser before public internet exposure.
3. **No built-in TLS:** Terminate TLS at Caddy/nginx/Ingress when exposing `--host 0.0.0.0`.
4. **No remote installer URL:** Do not advertise a `curl ... | sh` URL until signed release artifacts are published.
