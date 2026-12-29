# Helix Runtime — Target Platform Architecture

```mermaid
flowchart TD
    A["A. Public API, CLI & SDKs (C ABI, OpenAI HTTP/SSE, Ollama-style CLI, Py/JS/cURL SDKs)"] --> B["B. Daemon & Model Lifecycle (helix_model_mgr, helix_registry, SHA-256)"]
    B --> C["C. Scheduler & Continuous Batching (helix_batch_engine, fair admission, cancellation)"]
    C --> D["D. Architecture Plugin Registry & Validator (arch_registry, arch_validate)"]
    D --> E["E. Universal Model Format Layer (model_format: GGUF, Safetensors, HF shard index, BDM1)"]
    E --> F["F. Computation Graph & Execution Planner (op_graph, exec_planner, fusion & lifetime)"]
    F --> G["G. Quantization, MoE & Kernel Layer (quant_registry, moe_engine, SIMD p16, SPIR-V)"]
    G --> H["H. Unified Memory & KV Layer (mem_manager, kv_paged, kv_prefix, kv_mla)"]
    H --> I["I. Hardware Backends (CPU, Vulkan dlopen; CUDA/ROCm/Intel/Metal optional)"]
    I --> J["J. Multi-GPU & Distributed Runtime (dist_runtime: TP/PP/EP/DP/CP + auth TCP RPC)"]
```

## Design Principles

1. **Zero Lock-In:** Model architecture plugins, container formats, quantization descriptors, execution graphs, and hardware backends evolve independently.
2. **Honest Status Classification:** Every component reports `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT HARDWARE-VALIDATED`, or `NOT IMPLEMENTED`.
3. **Measured Hardware Routing:** `exec_planner` uses real measured device cost profiles; `mem_manager` strictly separates `DEDICATED_VRAM` from `SHARED_IGPU`.
4. **C17 Core, Minimal Dependencies:** Portable native C17 core with `dlopen` Vulkan loading (zero SDK headers required for CPU-only builds).
5. **Security by Default:** Strict integer-overflow, bounds, alignment, path-traversal, and authenticated RPC checks on every untrusted boundary.
