# Enterprise Deployment Guide (Docker, systemd, Kubernetes & Offline)

## 1. Docker (Non-Root, Multi-Stage)
```bash
docker build -f deployments/docker/Dockerfile -t helix-server:4.0.0-alpha.1 .
docker run --rm -p 127.0.0.1:8080:8080 \
  -e HELIX_API_KEYS="replace-with-strong-key" \
  -v /path/to/model.gguf:/models/model.gguf:ro \
  helix-server:4.0.0-alpha.1
```
*(Model weights are never baked into the image. Runtime executes as UID/GID `10001`.)*

## 2. systemd
1. Copy `helix` and `helix-server` to `/usr/local/bin/`.
2. Create system user `helix` and `/etc/helix/helix-server.env` (`0600`, containing `HELIX_MODEL_PATH`, `HELIX_THREADS`, `HELIX_CTX_SIZE`, `HELIX_API_KEYS`).
3. Install `deployments/systemd/helix-server.service` into `/etc/systemd/system/` and run `systemctl enable --now helix-server`.

## 3. Kubernetes
Apply `deployments/kubernetes/helix-server.yaml` after creating a `helix-secrets` Secret (`HELIX_API_KEYS`) and `helix-models-pvc` containing the GGUF model.

## 4. Offline / Air-Gapped Deployment
1. Package built binaries (`helix`, `helix-server`, `libbdna.so`), `libpcre2-8` RPM/DEB, `sha256sum` manifest, `docs/legal/SBOM.spdx.json`, `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md`.
2. Ship model GGUF weights separately under their own upstream model license (e.g., Apache-2.0 for Qwen3).
3. Verify checksums before deployment; roll back by restoring the previous binary tarball and restarting `helix-server`.

*Honest note:* Container/Kubernetes manifests have not yet been executed on a Docker/K8s cluster during this local session (Docker daemon cleared earlier).
