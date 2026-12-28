# Quantization Format Support & Block Layouts

All GGUF block sizes are checked at compile time with `_Static_assert` in [qwen_quant.c](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/src/gguf/qwen_quant.c).

| Format | Block Elements | Block Bytes | Status | Kernels Implemented | Notes |
|---|---:|---:|---|---|---|
| `F32` | 1 | 4 | Implemented & verified | Scalar, AVX2+FMA | Used for norm tensors |
| `F16` | 1 | 2 | Implemented & verified | Scalar, AVX2+F16C | Also used for F16 KV-cache |
| `BF16` | 1 | 2 | Implemented & verified | Scalar | Dequantized accurately |
| `Q4_0` | 32 | 18 | Implemented & verified | Scalar | Reference support |
| `Q4_1` | 32 | 20 | Implemented & verified | Scalar | Reference support |
| `Q8_0` | 32 | 34 | Implemented & verified | Scalar, AVX2+FMA | Reference support |
| `Q4_K` | 256 | 144 | Implemented & verified | Scalar, AVX2-F32, AVX2-I8, AVX-512VL+VNNI (`vec_dot1`, `vec_dot4`, `matvec4`) | 81.7% of Qwen3-0.6B transformer body |
| `Q5_K` | 256 | 176 | Implemented & verified | Scalar, AVX2-I8, AVX-512 VNNI | Branchless high-bit mask extraction |
| `Q6_K` | 256 | 210 | Implemented & verified | Scalar, AVX2-F32, AVX2-I8, AVX-512 VNNI (`vec_dot1`, `vec_dot4`) | `output.weight` + 14 `ffn_down` + 14 `attn_v` |
| `Q8_K` | 256 | 292 | Activation format | Scalar quantizer + planned SIMD quantizer | `d` (f32), `qs[256]` (int8), `bsums[16]` (int16) |
| `Q2_K` / `Q3_K` / `IQ4_XS` | 256 | — | Planned | — | Candidate formats for LUT (T-MAC) engine |

## Numerical Tolerance Policy
- Every SIMD kernel is validated against its matching scalar reference in [test_qwen_quant.c](file:///home/sanjay/ai/bdna-ai-runtime-v2/bdna-ai-runtime/tests/test_qwen_quant.c).
- `Q4_K`/`Q6_K` integer paths match `scalar_q8k` within `~3e-6` per tensor row (including `x = -128` edge cases).
- End-to-end across 28 layers, `Q8_K` single-LSB `lrintf` differences can amplify through Qwen3's high-magnitude residual outlier channels; `avx2-f32` vs `scalar` matches at `cos = 1.00000000`.
