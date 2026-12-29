# Helix Control Center (Optional)

Standalone zero-dependency dashboard that connects directly to `helix-server` (`/health`, `/v1/admin/status`).
- **No secrets embedded** in frontend files; API key is kept strictly in JS session memory.
- **No fake demo metrics** — all values come live from the connected server.
- Serve locally with: `python3 -m http.server 8090 --directory control-center`
