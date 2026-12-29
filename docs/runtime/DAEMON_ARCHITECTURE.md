# Daemon Architecture (`helix-server --daemon`)

## Overview

`helix-server` runs in two modes using the same C17 POSIX binary:

1. **Daemon mode (Helix 4.2 default when `--model` is omitted):** loads models on demand from `~/.helix/`, binds `127.0.0.1:11434`, enforces single-instance locking, and exposes both Ollama-compatible (`/api/*`) and OpenAI-compatible (`/v1/*`) endpoints.
2. **Direct single-model mode (`--model PATH`, Helix 4.1 compatible):** preloads a single GGUF file immediately for container/Kubernetes deployments and scoped-auth setups.

## Local Storage Layout (`$HELIX_HOME`, default `~/.helix`)

```text
~/.helix/
  models/     # Reserved model staging
  manifests/  # Versioned JSON manifests (schema_version: 1)
  blobs/      # Content-addressed GGUF blobs (sha256-<hex>)
  logs/       # Structured JSON daemon logs (helixd.log)
  cache/      # Resumable partial downloads (*.part)
  config/     # Versioned config.json (schema_version: 1)
  run/        # helixd.lock (flock) and helixd.pid
```

## Operational Guarantees

- **No duplicate daemons:** Acquires non-blocking `flock(LOCK_EX | LOCK_NB)` on `~/.helix/run/helixd.lock` before binding.
- **Clear port errors:** Reports `port N on HOST is already in use` cleanly on `EADDRINUSE`.
- **Graceful shutdown:** Handles `SIGTERM` and `SIGINT`, stops accepting connections, removes PID file, unloads model, and frees runtime resources.
- **Privacy & security:** Structured logs never record API keys, `Authorization` headers, or prompt contents. Public `/api/*` and `/v1/models` responses never expose private host filesystem paths.
