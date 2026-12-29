# Helix Runtime 4.0 — Component Boundaries

## Design Rule
Keep the C17 inference core strictly free of C++, HTTP servers, JSON frameworks, web UIs, GPU SDKs, or external LLM runtimes (`llama.cpp` / GGML). All serving, management, and deployment layers sit **outside** the core runtime boundary and talk to it through a versioned, opaque-handle C ABI.

| Layer | Current Location | Target 4.0 Location | Allowed Dependencies | Forbidden Dependencies |
|---|---|---|---|---|
| **Core Runtime** | `src/gguf/`, `src/simd/`, `src/core/`, `include/bdna*.h` | Extend with `include/helix/*.h`, `src/runtime/` | C17 stdlib, `libm`, `pthread`, `libpcre2-8` | C++, HTTP/TLS, `llama.cpp`, GGML, GPU SDKs |
| **CLI** | `src/cli/helix_cli.c` | Retain & align to `include/helix/*.h` | Core Runtime API | Server/UI frameworks |
| **Serving Layer (M3)** | *Not yet implemented* | `server/{api,auth,scheduler,streaming,accounting}/` | Core Runtime C ABI, lightweight HTTP/TLS | Reaching into private runtime structs |
| **Control Center (M5)** | *Not yet implemented* | `control-center/` (optional, separate) | Helix Server HTTP API only | Direct memory/model access, embedded secrets |
| **Reference Tests** | `tests/reference/` | Retain out-of-tree | External `llama.cpp` (never linked into Helix) | Any link into `libbdna` or `helix` |
| **Deployments (M6)** | *Not yet implemented* | `deployments/{docker,systemd,kubernetes}/` | Built binary + SBOM + external model volume | Bundled model weights |

## Multi-Tenant Isolation Rules (Required for M2/M3)
1. **Per-request context isolation:** Every active request owns an isolated KV block set and cancellation token. No prompt or KV tensor bytes may leak across requests or API keys.
2. **Prefix caching (if enabled in M2):** Must be scoped to explicit tenant/API-key namespace or disabled by default across tenants.
3. **Model lifecycle:** Model weights are immutable and read-only (`mmap` / immutable `p16` panels); unloading blocks until active request refcount reaches `0`.
4. **Error boundary:** Public APIs return structured `bdna_status_t` / error strings; no `abort()` or `exit()` inside library paths.
