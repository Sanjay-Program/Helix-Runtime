# BDNA Architecture v2.0

> **Correction note (2026-12-25):** This file is retained as design history.
> Statements below such as "Full OpenCV replacement", "stub for v2.1", and
> the list of modules under `src/backends/` and `src/formats/` do not describe
> verified current status. Use
> [architecture/overview.md](architecture/overview.md),
> [BDNA_CURRENT_STATE_AUDIT.md](BDNA_CURRENT_STATE_AUDIT.md), and
> [architecture/IMPLEMENTATION_INVENTORY.md](architecture/IMPLEMENTATION_INVENTORY.md)
> for evidence-based status. This file is kept for historical context only.

## Fixes from v1 Review

1. **BDNA_SIMD_FMA** - Properly declared in enum
2. **posix_memalign** - Replaced aligned_alloc (UB-safe, no size-multiple requirement)
3. **time.h** - Included in tensor.c for bdna_init()
4. **Allocation rounding** - All tensor allocations rounded to 64-byte boundary
5. **Real exp polynomial** - No _mm256_exp_ps dependency; uses minimax polynomial
6. **GEMM remainder handling** - Non-multiple-of-8 shapes handled with variable micro-kernels
7. **Q4_0 convention** - Matches llama.cpp: unsigned 0..15 nibble, scale=amax/8
8. **NULL checks** - Added after all allocations in SIMD/graph paths
9. **Real DAG IR** - Kahn topological sort with producer/consumer edges
10. **Thread safety documented** - Views are single-threaded by design

## New in v2.0

- **Tree Ensemble Core**: Isolation Forest with branchless traversal
- **Graph-ML Core**: Sparse scatter/gather, temporal memory, k-NN sampling
- **Computer Vision**: Full OpenCV replacement (load, resize, blur, Sobel, normalize)
- **MediaPipe Pipelines**: Face mesh, pose estimation skeletons
- **Lock-free thread pool**: Chase-Lev work-stealing deque (stub for v2.1)
- **mmap loading**: Zero-copy model loading (stub for v2.1)
- **Offline compiler**: Shape-specialized codegen (stub for v2.1)

## Directory Structure

```
bdna-ai-runtime/
├── include/bdna.h          # Single public header
├── src/
│   ├── core/               # Tensor, arena, math, fp16
│   ├── simd/               # AVX2, NEON, scalar, dispatch
│   ├── ops/                # BLAS, elementwise, norm
│   ├── nn/                 # Layers, activations
│   ├── graph/              # DAG IR, topo sort, optimizer
│   ├── quant/              # Q4_0, Q8_0, dequantization
│   ├── tree/               # Isolation Forest, decision trees
│   ├── graphml/            # TGN sparse operations
│   ├── cv/                 # Image processing
│   ├── pipeline/           # Face mesh, pose
│   ├── backends/           # CPU, CUDA, Metal
│   └── formats/            # .bdna, ONNX, GGUF
├── tests/                  # 6 test suites
├── benchmarks/             # GEMM, ResNet-50
├── examples/               # MLP, quantize, pipeline
└── python/bdna/            # Python bindings
```

## Verification status

The 70-phase descriptions and README speed claims are product history, not current verification evidence.
Current implementation status is maintained in
[docs/architecture/IMPLEMENTATION_INVENTORY.md](architecture/IMPLEMENTATION_INVENTORY.md).
The native model execution audit is maintained in
[docs/architecture/MODEL_EXECUTION_AUDIT.md](architecture/MODEL_EXECUTION_AUDIT.md).
