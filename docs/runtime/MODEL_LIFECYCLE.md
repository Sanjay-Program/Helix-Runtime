# Model Lifecycle & Storage Integrity

## Verified Catalog (Built-In)

Only models verified directly by Helix's GGUF loader are included in the built-in catalog:

| Alias | Quant | Approx Size | SHA-256 |
|---|---|---|---|
| `qwen3:0.6b` | `Q4_K_M` | ~462 MiB | `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14` |
| `qwen3:1.7b` | `Q4_K_M` | ~1.2 GiB | `72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb` |
| `qwen3:4b` | `Q4_K_M` | ~2.4 GiB | `fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3` |

## Integrity & Deduplication

1. **Pure C17 SHA-256 (FIPS 180-4):** Verified in `tests/test_registry.c` with standard vectors.
2. **GGUF validation:** Calls `bdna_gguf_open()` before registering any file; rejects corrupt magic, truncated files, and malformed headers.
3. **Atomic downloads with resume:** `helix pull` downloads via `execvp("curl", ...)` (no shell) into `~/.helix/cache/<name>.gguf.part` with `-C -`, verifies SHA-256, validates GGUF, then atomically renames into `~/.helix/blobs/sha256-<hex>`.
4. **Content-addressed dedup:** Registering an alias pointing to an already-stored SHA-256 reuses the single blob in `blobs/`.
5. **Safe deletion:** `helix rm` and `POST /api/delete` refuse to remove a currently loaded model (`HTTP 409 Conflict`). Deleting an alias only unlinks the blob if no other manifest references that digest.
