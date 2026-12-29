# Helix Runtime 4.2 — CLI Reference

`helix` provides an Ollama-style local model workflow while preserving all direct `.gguf` inference and benchmarking commands.

## Platform & Daemon Commands

| Command | Description |
|---|---|
| `helix --version` / `helix version` | Print Helix version and ABI version |
| `helix list` / `helix models` | List locally registered models, digests, sizes, and verified catalog |
| `helix pull <model> [--url URL] [--sha256 HEX]` | Download (resumable `-C -`), verify SHA-256, validate GGUF, and register |
| `helix create <name> --from /path/to/model.gguf` | Validate GGUF, compute SHA-256, deduplicate blob, and register alias |
| `helix show <model>` | Print manifest metadata (digest, arch, quant, context, vocab, source) |
| `helix rm <model>` | Remove manifest and unreferenced blob (refuses if loaded in daemon) |
| `helix run <model> [--prompt TEXT] [--max-tokens N] [--temperature F] [--keep-alive SEC]` | Auto-start daemon if needed, load model, open persistent multi-turn chat |
| `helix serve [--foreground] [--host H] [--port P] [--threads N] [--ctx-size N] [--keep-alive SEC] [--memory-limit-mb N]` | Start persistent Helix daemon (default `127.0.0.1:11434`) |
| `helix daemon start\|stop\|status` | Manage background daemon process via PID/lock files |
| `helix ps` | Show loaded model, lifecycle state, backend, RSS, context, active requests, keep-alive |
| `helix stop [model]` | Unload the active model from memory without stopping the daemon |
| `helix status` | Show daemon reachability, `HELIX_HOME`, and loaded model status |
| `helix config` / `helix config show` | Display current configuration from `~/.helix/config/config.json` |
| `helix config set <key> <value>` | Update and persist a configuration key |

## Configuration Keys

| Key | Default | Notes |
|---|---|---|
| `host` | `127.0.0.1` | Bind address |
| `port` | `11434` | HTTP API port (`1..65535`) |
| `default_model` | `qwen3:0.6b` | Default alias |
| `ctx_size` | `2048` | KV-cache context size (`64..32768`) |
| `threads` | `4` | Worker threads (`1..256`) |
| `keep_alive_sec` | `300` | Idle unload timeout (`0` = keep loaded until stopped) |
| `memory_limit_mb` | `0` | Optional memory cap (`0` = disabled) |
| `log_level` | `info` | Structured log verbosity |
| `api_key` | `""` | Optional bearer token for local API |
| `cors_origin` | `""` | Optional explicit CORS origin (disabled by default) |

## Legacy Direct-GGUF Commands (Preserved)

- `helix info`
- `helix inspect MODEL.gguf`
- `helix run MODEL.gguf --prompt TEXT [options]`
- `helix chat MODEL.gguf [options]`
- `helix benchmark MODEL.gguf [options]`
- `helix test-model MODEL.gguf [options]`
