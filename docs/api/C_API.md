# Helix Runtime 4.0 — C17 API Reference

Headers: `include/helix/{version,model,runtime,server}.h` (`HELIX_ABI_VERSION = 1`).  
Implementation: `src/runtime/helix_runtime.c` (zero C++/HTTP/GPU dependencies).

- **Versioning:** `helix_version_string()`, `helix_abi_version()`.
- **CPU Capabilities:** `helix_cpu_detect()`, `helix_backend_list()`, `helix_backend_name()`.
- **Cancellation:** `helix_cancel_init()`, `helix_cancel_set()`, `helix_cancel_is_set()`.
- **Runtime Lifecycle:** `helix_runtime_create()`, `helix_runtime_destroy()`, `helix_runtime_last_error()`.
- **Model Lifecycle (refcounted):** `helix_model_load()`, `helix_model_unload()` (returns `HELIX_ERR_BUSY` while contexts exist), `helix_model_info()`, `helix_model_mem_stats()`, `helix_model_refcount()`.
- **Tokenization:** `helix_tokenize()`, `helix_detokenize_piece()`, `helix_is_stop_token()`.
- **Context & Execution:** `helix_ctx_create()`, `helix_ctx_destroy()`, `helix_ctx_reset()`, `helix_ctx_pos()`, `helix_prefill()`, `helix_decode()`, `helix_sample()`.

See `tests/test_helix_api.c` for a verified end-to-end example.
