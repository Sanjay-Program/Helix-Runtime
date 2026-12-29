# Interactive Usage (`helix run`)

## Starting a Persistent Session

```bash
helix run qwen3:0.6b
```

What happens automatically:
1. Resolves `qwen3:0.6b` from `~/.helix/manifests/`. If missing, prints exact `helix pull` / `helix create` instructions.
2. Starts the local `helix-server --daemon` if it is not already running.
3. Loads the model once into memory and displays model, architecture, quantization, size, context length, and daemon address.
4. Opens a streaming multi-turn conversation using `/api/chat` over SSE.
5. Keeps conversation history across turns without restarting or reloading the model.

## In-Session Commands

| Command | Action |
|---|---|
| `/help` | List interactive commands |
| `/clear` | Clear conversation history |
| `/info` | Query `/api/ps` for live model state, backend, RSS, and reuse count |
| `/save [FILE]` | Save conversation transcript (default: `helix_chat.txt`) |
| `/exit` / `/quit` | Leave chat session (model stays warm for `keep_alive_sec`, or unloads immediately if `--keep-alive 0`) |

## One-Shot Prompt Through the Daemon

```bash
helix run qwen3:0.6b --prompt "Explain KV caching in two sentences."
```

The model remains loaded in memory according to `keep_alive_sec` so subsequent commands respond without GGUF reload overhead.
