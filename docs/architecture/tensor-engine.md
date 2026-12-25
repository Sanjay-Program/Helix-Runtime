# Tensor engine

Source: `include/bdna_tensor.h`, `src/core/tensor.c`, `src/core/memory.c`.

## Descriptor

```c
typedef struct bdna_tensor {
    void*          data;
    int64_t        shape[BDNA_MAX_DIMS];
    int64_t        stride[BDNA_MAX_DIMS];
    int            ndim;
    bdna_dtype_t   dtype;
    size_t         nbytes;
    bdna_tensor_layout_t layout;
    int64_t        nnz;
    int32_t*       row_ptrs;
    int32_t*       col_indices;
    /* block-sparse metadata */
    int            block_size;
    int64_t        num_blocks;
    int32_t*       block_row_indices;
    int32_t*       block_col_indices;
    /* ternary metadata */
    float          ternary_scale;
    char           name[BDNA_MAX_TENSOR_NAME];
} bdna_tensor_t;
```

Limits: `BDNA_MAX_DIMS` is 8, `BDNA_MAX_TENSOR_NAME` is 64.

### Dtypes

`bdna_dtype_t` declares F32, F16, BF16, Q8_0/Q8_1, Q4_0/Q4_1, Q4_K, Q5_0/Q5_1,
Q5_K, Q6_K, Q2_K, I8, and I4. `bdna_dtype_size` returns a nominal element size.
Most tensor operations and tests exercise F32. Quantized and integer storage
is used by specific quantization helpers, not as a general compute dtype.

### Layout and strides

- Dense C layout is the default.
- Strides are stored in **bytes**.
- Allocation size is rounded up to a 64-byte boundary.
- Dense data is zero-initialized at creation.

### Memory source

`bdna_tensor_create*` allocates from the calling thread's workspace
(`bdna_workspace_alloc`). `bdna_tensor_create_in_arena` allocates from a
caller-provided `bdna_allocator_t`. This means the lifetime is bounded by the
workspace reset or arena destruction, not by `bdna_tensor_free`.

## Operations

| Operation | Function | Notes |
|---|---|---|
| Create dense | `bdna_tensor_create`, `_1d`…`_4d` | Assert ndim range in debug builds |
| Create sparse CSR | `bdna_tensor_create_sparse_csr` | 2D metadata, workspace data |
| Create in arena | `bdna_tensor_create_in_arena` | Explicit arena ownership |
| View | `bdna_tensor_view` | Shared data with offset and new shape |
| Reshape | `bdna_tensor_reshape` | Requires contiguous storage and equal element count |
| Transpose | `bdna_tensor_transpose` | Swaps shape and stride entries; does not move data |
| Slice | `bdna_tensor_slice` | Copies metadata, adjusts data pointer and `nbytes` |
| Fill / zeros / ones / eye | `bdna_tensor_fill_f32` etc. | F32 payloads |
| Random | `bdna_tensor_randn`, `bdna_tensor_uniform` | F32 payloads |
| Element access | `bdna_tensor_get_f32`, `bdna_tensor_set_f32` | Respects strides |
| Block sparse | `bdna_tensor_to_block_sparse` | Requires 2D dense F32 and divisible block size |
| Ternary | `bdna_tensor_to_ternary` | Packed packed layout; see `tests/test_quant.c` |

## Execution path

```mermaid
flowchart TD
    A["Caller: bdna_tensor_create_2d"] --> B["bdna_tensor_create_in_arena(NULL, ...)"]
    B --> C["bdna_workspace_alloc(metadata)"]
    C --> D["compute_strides / compute_nbytes"]
    D --> E["bdna_workspace_alloc(data, rounded to 64B)"]
    E --> F["memset zero"]
    F --> G["bdna_tensor_t*"]
    G --> H["bdna_gemv_f32 / bdna_gemm_f32"]
    H --> I["simd_dispatch.c\npthread_once init_dispatch"]
    I --> J["AVX2/FMA if detected\nelse NEON if compiled\nelse scalar"]
```

## Validation and limits

- `bdna_tensor_reshape` returns `BDNA_ERR_SHAPE` when element counts differ
  and `BDNA_ERR_INVALID` for null or non-contiguous inputs.
- `bdna_tensor_transpose` and `bdna_tensor_slice` return `BDNA_ERR_INVALID`
  for null inputs or out-of-range dimensions/indices.
- Shape arithmetic in the generic tensor creation path is not fully
  overflow-checked or negative-checked. Do not pass untrusted shapes without
  bounding them. The Safetensors loader has separate checked arithmetic.
- The verified model path does not use these workspace tensors for weights; it
  has model-owned weight storage and validated loaders.

## Tests

- `tests/test_tensor.c` — dense create, fill, get/set, eye, view, reshape,
  transpose, slice, sparse CSR metadata.
- `tests/test_public_api.c` — explicit invalid-input checks that stay active in
  Release builds.
- `tests/test_gemm.c` — GEMV/GEMM dispatch against scalar references.
