# Architecture overview

BDNA has two related surfaces:

1. A **general tensor/graph library** (`include/bdna.h`,
   `include/bdna_tensor.h`, `src/core`, `src/ops`, `src/nn`, `src/graph`,
   `src/simd`).
2. A **model runtime** (`include/bdna_model.h`, `src/model/model.c`) that
   loads specific model formats and executes verified transformer checkpoints.

The verified model path uses its own model-local execution loop and kernels.
It does not automatically compile the model through the general graph IR.
This distinction matters when reading the code and the docs.

## Component map

```mermaid
flowchart LR
    subgraph Public["Public headers"]
        H1["bdna.h"]
        H2["bdna_tensor.h"]
        H3["bdna_memory.h"]
        H4["bdna_model.h"]
    end

    subgraph Core["Core"]
        T["src/core/tensor.c"]
        M["src/core/memory.c"]
        TH["src/core/thread.c"]
        MATH["src/core/math.c\nsrc/core/fp16.c"]
    end

    subgraph Compute["Compute"]
        GR["src/graph/graph_ir.c"]
        BL["src/ops/blas.c"]
        NN["src/nn/layers.c\nsrc/nn/activations.c"]
        SIMD["src/simd/simd_dispatch.c"]
        SD["src/simd/simd_scalar.c"]
        AV["src/simd/simd_avx2.c\nsrc/simd/generated_kernels.c"]
        NE["src/simd/simd_neon.c"]
    end

    subgraph Model["Model runtime"]
        ML["src/model/model.c"]
        TK["Tokenizer adapter\n(byte level / HF BPE)"]
        RT["TinyStories byte-GPT\nSmolLM Llama F32/Q8"]
        LOAD["BDM1 / Safetensors / BDQ8"]
    end

    subgraph Bindings["Bindings"]
        PY["python/bdna/__init__.py\nctypes"]
    end

    H1 --> T
    H1 --> GR
    H2 --> T
    H3 --> M
    H4 --> ML
    T --> M
    T --> SIMD
    GR --> BL
    GR --> NN
    BL --> SIMD
    NN --> SIMD
    SIMD --> SD
    SIMD --> AV
    SIMD --> NE
    ML --> LOAD
    ML --> RT
    ML --> TK
    ML --> SIMD
    PY --> H1
    PY --> H4
```

## Layers

| Layer | Responsibility |
|---|---|
| Public headers | Types, constants, status codes, API declarations |
| Core | Tensor metadata and data, allocators, workspaces, thread pool, math helpers |
| Graph | SSA values, DAG nodes, scheduling, backward pass, optimization pass flags |
| Ops and NN | BLAS operations, layers, activations, optimizers, experimental helpers |
| SIMD | Runtime detection, dispatch table, scalar and target-specific kernels |
| Model | Config validation, weight loading, KV-cache execution, tokenizers, sampling |
| Bindings | Python `ctypes` wrappers around public C functions |

## Data flow

```mermaid
sequenceDiagram
    participant Caller
    participant Loader as "model.c loader"
    participant Weights as "Model weights (owned)"
    participant Tokenizer
    participant Decoder as "Transformer forward"
    participant Cache as "KV cache"

    Caller->>Loader: config + weights path
    Loader->>Loader: validate config and file bounds
    Loader->>Weights: allocate and load tensors
    Caller->>Tokenizer: encode prompt text
    Tokenizer-->>Caller: token IDs
    Caller->>Decoder: prefill(token IDs)
    Decoder->>Cache: write K/V per position
    Decoder-->>Caller: logits
    loop decode
        Caller->>Decoder: next token
        Decoder->>Cache: append K/V
        Decoder-->>Caller: logits / next token
    end
```

## What is verified

- Two exact checkpoints with external reference tests.
- Default tensor/graph/model unit tests in CTest.
- Python model/tokenizer wrapper test when a checkpoint fixture is configured.

Everything else is experimental or unimplemented. See the
[current-state audit](../BDNA_CURRENT_STATE_AUDIT.md) for the evidence table.
