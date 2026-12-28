# Helix 3.4 — Memory Engine & Accounting Analysis

**Model:** `Qwen3-0.6B-Q4_K_M.gguf` (`461.8 MiB` file)  
**Host:** `7.4 GiB` RAM, `2.15–2.25 GiB` `MemAvailable` during Helix 3.4 tests.

## 1. Dynamic KV-Cache Growth (`ensure_kv_cap`)

Helix 3.4 allocates KV-cache starting at `min(ctx_size, 256)` tokens and doubles capacity (`256 → 512 → 1024 → 2048 → 4096`) only when sequence length crosses the current tier, preserving fast layer-major indexing:

| Context (`f16` KV) | Initial `kv_alloc` | Reserved `kv_max` | Initial Savings |
|---:|---:|---:|---:|
| `ctx=512` | **`28.0 MiB`** | `56.0 MiB` | `50%` |
| `ctx=2048` | **`28.0 MiB`** | `224.0 MiB` | **`87.5%` (8×)** |
| `ctx=4096` | **`28.0 MiB`** | `448.0 MiB` | **`93.75%` (16×)** |

## 2. Measured Memory Breakdown

| Run Configuration | Peak RSS | PSS | USS | Anonymous | File-Backed |
|---|---:|---:|---:|---:|---:|
| `ctx=512`, `b32`, `p16` (`4T`, `tg128`) | **`436.8 MiB`** | `434.9 MiB` | `434.9 MiB` | `423.3 MiB` | `14.2 MiB` |
| `ctx=2048` short (`32+32` tok, dynamic KV) | **`426.8 MiB`** | `424.9 MiB` | — | `413.4 MiB` | — |
| `ctx=512`, `b32`, `--no-repack` (`2T`) | **`412.1 MiB`** | — | — | — | — |
| `ctx=512`, `b64`, `p16` (`4T`) | `438.7 MiB` | — | — | — | — |
| `ctx=1024`, `pp512`, `online` (`4T`) | `536.4 MiB` | — | — | — | — |
| `llama-bench` (`2T`, prior ref) | `746.8 MiB` | — | — | — | — |

- **`repack_bytes` (`p16`):** `385.4 MiB` (source mmap pages released via streamed 32-panel chunking + `madvise(MADV_DONTNEED)`, leaving only `14.2 MiB` file-backed!).
- **Scratch buffers:** `2.7 MiB` (`ctx=512`, `b32`), `3.1 MiB` (`ctx=2048`, `b32`), `3.6 MiB` (`ctx=4096`, `b32`).
- **Tied-embedding safety:** When `output.weight == token_embd.weight`, `output_p16` is repacked non-destructively only if `MemAvailable > need + 512 MiB`.
- **Non-tied repack guard:** On 8 GB hosts, `p16` repacking is skipped safely when `MemAvailable <= file_size / 2 + 384 MiB`.
