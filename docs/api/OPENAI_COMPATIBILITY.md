# OpenAI & Ollama API Compatibility

Default daemon URL: `http://127.0.0.1:11434`

## Endpoints

### Ollama-Style Management & Inference
| Method & Path | Purpose |
|---|---|
| `GET /api/version` | Runtime version |
| `GET /api/tags` | List registered models (no private paths) |
| `POST /api/show` | Model manifest metadata & live load state |
| `GET /api/ps` | Currently loaded model, RSS, backend, keep-alive, reuse count |
| `POST /api/generate` | Single-prompt inference (`stream: true` uses SSE) |
| `POST /api/chat` | Multi-turn chat inference (`messages[]`, `stream: true` uses SSE) |
| `POST /api/pull` | Pull verified catalog model or explicit HTTP/HTTPS URL + SHA-256 |
| `POST /api/create` | Register a local GGUF file (`name`/`model`, `from`/`path`) |
| `POST /api/stop` | Unload active model (`409` if busy) |
| `POST /api/delete` | Delete manifest/unreferenced blob (`409` if loaded) |

### OpenAI-Compatible API
| Method & Path | Purpose |
|---|---|
| `GET /v1/models` | List models and lifecycle states |
| `POST /v1/chat/completions` | Chat completions (`system`, `user`, `assistant`, SSE streaming, `stop`, `usage`) |
| `POST /v1/completions` | Text completions (SSE streaming, `stop`, `usage`) |

### Health & Observability (Helix 4.1 Preserved)
- `GET /health`, `GET /ready`, `GET /metrics`, `GET /v1/admin/status`

## Supported Parameters

- `model`, `messages` (`system` / `user` / `assistant`), `prompt`
- `temperature`, `top_p`, `top_k`
- `max_tokens`, `max_completion_tokens`, `num_predict`
- `stop` (string or array of strings)
- `stream` (`true` → `text/event-stream` SSE with `data: [DONE]`)
- `keep_alive` (per-request idle timeout override in seconds)

## Python OpenAI SDK Example

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="helix-local")
resp = client.chat.completions.create(
    model="qwen3:0.6b",
    messages=[{"role": "user", "content": "Explain machine learning concisely."}],
)
print(resp.choices[0].message.content)
```

## Authentication Note

When `api_key` / `HELIX_API_KEYS` is unset in local daemon mode, requests to `127.0.0.1:11434` are accepted without strict token checking so local OpenAI SDK usage works out of the box. When configured (recommended for `--host 0.0.0.0`), scoped bearer authentication (`infer`, `metrics`, `admin`) is strictly enforced.
