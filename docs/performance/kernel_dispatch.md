# Kernel Dispatch & CPU Feature Detection

## Runtime Detection
Helix detects CPU extensions at runtime via CPUID and verifies OS save-state support (`XGETBV(0)`):
- `BDNA_SIMD_AVX2` + `BDNA_SIMD_FMA` → `avx2-f32`, `avx2-i8`
- `BDNA_SIMD_AVX512F | AVX512BW | AVX512VL | AVX512_VNNI` → `avx512-vnni`
- `BDNA_SIMD_AVX512_VBMI` (planned flag) → experimental `VPERMB` LUT kernels

Explicitly requesting an unsupported mode via `--kernel` returns `BDNA_ERR_UNSUPPORTED` rather than executing an illegal instruction or silently falling back.

## Measured Dispatch Policy (Intel Core i3-1125G4)

| Format | Operation | Selected Kernel | Reason |
|---|---|---|---|
| `Q4_K` | `p16` repacked GEMV & GEMM (default on VNNI) | 512-bit `AVX-512 VNNI` broadcast-`VPDPBUSD` (`16×1`, `16×4`, `16×8`) | Zero `hsum`, zero `inserti64x4`; beats `p8` 256-bit at `1T` (`1.51×`), `2T` (`1.54×`), and `4T` (`1.11×`) |
| `Q6_K` | `p16` repacked GEMV & GEMM (default on VNNI) | 512-bit `AVX-512 VNNI` broadcast-`VPDPBUSD` (`16×1`, `16×4`) | `+0.95%` repack size; streamed with chunked `madvise(MADV_DONTNEED)` |
| `Q4_K` | `--no-repack` mmap GEMV | Pure 256-bit `AVX-512VL+VNNI` `matvec4` | Low-RAM fallback (`412.2 MiB` peak RSS) |
| `Q5_K` | Decode GEMV (`1` tok) | 512-bit `AVX-512 VNNI` (branchless high-bit mask) | `37.02 ns/blk` vs `51.80 ns/blk` AVX2-I8 |
| `Q8_K` | Activation quantization | `AVX2` (`bdna_ggml_quantize_row_q8_k_avx2`) | Exact scalar bit-for-bit parity verified in `test_qwen_quant` |
| `RMSNorm` / `SiLU` / `Softmax` | Vector norms & activations | `AVX2 + FMA` (minimax `2^x`, clamped `[-80, 80]`) | `silu+q8` **`14.17×`**, `norm+q8` **`7.05×`** on `pp128` `4T` |
| `F16` KV | Store & causal attention | `AVX2 + FMA + F16C` (`cvtps_ph`/`cvtph_ps`) + strided parallel prefill | Eliminates triangular causal load imbalance across threads |
| Any | Reference / fallback | Scalar C17 | Exact numerical oracle |

## Policy Rules
- Never choose a wider instruction set purely by register width — keep the measured winner per `(format, op, cpu)`.
- Retain scalar fallbacks for every quantized format.
