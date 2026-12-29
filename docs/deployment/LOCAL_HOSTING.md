# Local Hosting Guide

## Start & Stop the Daemon

```bash
helix serve                          # background daemon on 127.0.0.1:11434
helix serve --foreground             # foreground with live JSON logs
helix serve --host 0.0.0.0 --port 11434
helix daemon status
helix daemon stop
```

## Systemd User Service

After running `./scripts/install.sh`:

```bash
systemctl --user daemon-reload
systemctl --user enable --now helixd.service
systemctl --user status helixd.service
journalctl --user -u helixd.service -f
```

## Exposing Beyond Localhost

Before binding `--host 0.0.0.0`, configure:
- `HELIX_API_KEYS` (inference key), `HELIX_ADMIN_KEYS` (admin/mutation endpoints), `HELIX_METRICS_KEYS`
- `HELIX_CORS_ORIGIN` (explicit origin only if browser apps call Helix directly)
- TLS termination via Caddy, nginx, or a reverse proxy

## Low-Memory Defaults (8 GB Laptops)

- Use `qwen3:0.6b` (~420–445 MiB RSS) or `qwen3:1.7b` (~1.15 GiB RSS).
- Avoid running `qwen3:4b` (~2.8 GiB RSS) alongside memory-heavy apps.
- Tune `helix config set keep_alive_sec 120` or `helix config set memory_limit_mb 2048` to reclaim RAM automatically when idle.
