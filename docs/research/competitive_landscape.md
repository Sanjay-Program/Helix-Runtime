# Competitive Landscape & Algorithmic Research — Helix 3.0

**Host Reference:** Intel Core i3-1125G4 (Tiger Lake-LP, 4C/8T, L1d 4×48 KiB, L2 4×1.25 MiB, L3 8 MiB, `7.4 GiB` RAM, Fedora 43).  
**ISA Extensions Verified via `lscpu`:** `SSE2`, `AVX`, `AVX2`, `FMA`, `F16C`, `AVX-512F/DQ/BW/VL`, `AVX-512VNNI`, `AVX-512VBMI`, `AVX-512VBMI2`, `AVX-512BITALG`, `AVX-512VPOPCNTDQ`, `GFNI`.  
**Baseline Model:** `Qwen3-0.6B-Q4_K_M.gguf` (`484,220,320` B, SHA-256 `9acfc1e001311f34b4252001b626f2e466d592a42065f66571bff3790d4e1b14`).

---

## Summary Comparison Matrix

| Direction / Reference | Core Algorithm | Expected Benefit on i3-1125G4 | Extra Memory | CPU Requirements | Accuracy Impact | Difficulty | License Notes |
|---|---|---|---|---|---|---|---|
| **llama.cpp / GGML** | Online weight repacking (`q4_K_8x8`), integer `VPDPBUSD`, tiled prefill, FlashAttn online softmax, ngram spec | High on prefill (`2–3×`), moderate on decode (`1.2–1.3×`) | ~1× repacked weights (anonymous RAM) | AVX2 / AVX-512 VNNI | Exact K-quant parity | Medium | MIT (independent impl in Helix) |
| **T-MAC** (arXiv:2407.00088) | Bitplane partial-sum Lookup Tables (LUT) via byte permute (`PSHUFB`/`VPERMB`) | Highest for W1.58/W2/W3; **uncertain for Q4_K** (4-bit scales/mins + `VPDPBUSD` is strong on Tiger Lake) | Small LUT per activation group (fits L1) | SSSE3/AVX2 (`PSHUFB`) or **AVX-512VBMI (`VPERMB`)** | Exact for linear dot products; requires matching scale/min math | Medium–High | MIT (research reference only) |
| **oneDNN** | Blocked JIT `u8s8s32` BRGEMM + fused post-ops | Strong for large batch GEMM (`pp128+`); high reorder overhead at small `M` | Blocked weight copy + scratch | AVX2 / AVX-512 VNNI / AMX | Exact INT8/F32 | Medium (external dep) | Apache-2.0 (optional backend only) |
| **FlashAttention (CPU)** | Tiled Q/K/V + online softmax (`m`, `l` rescaling) | Eliminates `O(N²)` attention matrix writes; large win at `ctx >= 1024` | `O(tile)` scratch | AVX2/F16C/AVX-512F | Numerically equivalent to FP32 softmax | Low–Medium | BSD-3 (algorithm is public) |
| **K-quants / Q4_K / Q6_K** | Superblock (256 elems) 6-bit scales/mins, 4/5/6-bit weights | Already primary GGUF ecosystem format | Baseline (`372.4 MiB` body+head) | Integer SIMD (`maddubs`/`dpbusd`) | Well-characterized PTQ | Done | Format spec only |
| **GPTQ / AWQ / HQQ / BitNet** | Hessians / activation-aware scaling / zero-calibration / ternary `{-1,0,1}` | Smaller weights → less DRAM traffic during decode | Lower model size | LUT / integer dot | Requires offline requantization | High | Various (research only) |
| **N-gram Speculative Decoding** | Hash lookup of prior token continuations; batched target verify | **0 extra model RAM**; `2–4×` on repetitive/code prompts; `~1×` on creative text | Tiny hash table (<4 MiB) | Fast prefill (`M≥4`) | **Exact** target greedy distribution | Low–Medium | Public algorithm |
| **Draft-Model Speculation** | Small neural draft + target verify | Often **negative** on memory-bandwidth-bound CPU for a `0.6B` target | Full draft model RAM | Fast batched verify | Exact with rejection sampling | High | Public algorithm |

---

## Detailed Analysis

### A. llama.cpp / GGML (`https://github.com/ggml-org/llama.cpp`)
- **Algorithm:** GGML decouples storage format from compute format via *online repacking* (`repack.cpp`). On AVX-512 VNNI CPUs, `Q4_K` tensors are repacked into interleaved `8×8` blocks aligned to 64-byte cachelines so a single vector load feeds 8 rows/columns directly into `VPDPBUSD`, eliminating bit-shuffling and unaligned `144`-byte superblock straddling.
- **Why llama.cpp beats Helix 2.1 on `pp28` (`160.89` vs `55.29 tok/s` at 4T):**
  1. Helix 2.1 defaults to `batch_size=16`, forcing `pp28` into two chunks (`16 + 12`) and reading `250.68 MiB` of transformer weights **twice**.
  2. Helix 2.1's `bdna_ggml_matmul_q8k_rows` loops `t += 4` outside the row loop, re-reading every weight matrix `ceil(n_tok/4)` times (`7×` total across `16+12`).
  3. Helix 2.1 uses unaligned `144`-byte `Q4_K` and `210`-byte `Q6_K` blocks directly from mmap without contiguous repacking.
- **Why Helix 2.1 uses 45% less RSS (`411.0` vs `746.8 MiB`):** Helix 2.1 maps GGUF directly with zero anonymous repacked weight copy. Any Helix 3.0 repacking mode **must remain optional** (`--repack`) and honestly report both RSS and throughput.
- **Licensing:** `llama.cpp` is MIT. Helix remains completely independent — zero linking, zero copied source.

### B. T-MAC (`https://github.com/microsoft/T-MAC`, arXiv:2407.00088)
- **Algorithm:** Reformulates low-bit weight × high-bit activation (`mpGEMM`) into bitplane table lookups. For each group of 4 activation values `(a0, a1, a2, a3)`, precompute a 16-entry LUT of all signed/unsigned partial sums. Each 1-bit slice of 4 weights forms a 4-bit index used in `PSHUFB` (16-byte) or `VPERMB` (64-byte, **available on our i3-1125G4 via `avx512_vbmi`!**).
- **Critical Evaluation for Qwen3-0.6B `Q4_K_M` on Tiger Lake-LP:**
  - `Q4_K` is **4-bit unsigned** with **8 independent 6-bit scales and 8 independent 6-bit mins per 256-elem superblock**.
  - On Tiger Lake-LP, `VPDPBUSD` (`avx512_vnni`) computes **32 (256-bit) or 64 (512-bit) uint8×int8→int32 MACs per instruction**.
  - A 4-bit weight requires **4 bitplane lookups + 3 shifts/adds** per group of 4 activations, which may cost more instructions than `VPDPBUSD` unless multi-row weight/activation reuse amortizes LUT construction and `VPERMB` dominates.
  - **Therefore:** Helix 3.0 must **microbenchmark** `Q4_K` LUT (`PSHUFB` / `VPERMB`) against `avx512-vnni` and `avx2-i8` *before* touching production inference, and treat T-MAC LUT as highest upside for future `W1.58/Q2/Q3` formats.
- **Licensing:** MIT (research reference only).

### C. oneDNN (`https://github.com/uxlfoundation/oneDNN`)
- **Algorithm:** JIT-compiled blocked `u8s8s32` BRGEMM kernels with optional fused post-ops (bias, SiLU, residual).
- **Tradeoff:** Excels when `M` (prompt batch) is large (`M ≥ 64–128`) and weights are pre-reordered once at load time. Dynamic activation reordering and conversion from `Q4_K` sub-blocks to `s8` incur heavy overhead at small `M` (decode `M=1` and short prompts `pp28`).
- **Decision:** Keep oneDNN as an **optional** future plugin/benchmark target, never a mandatory dependency.
- **Licensing:** Apache-2.0.

### D. FlashAttention (CPU Equivalent)
- **Algorithm:** Tile `K`/`V` across sequence length in L1/L2-friendly chunks (e.g., `B_c = 64`), maintaining running `(max m, denom l, output acc)` with exponential rescaling (`exp(m_old - m_new)`).
- **CPU Benefit:** Avoids writing `O(n_heads × ctx)` score arrays and keeps `Q` in registers while streaming `F16` `K`/`V` via hardware **F16C** (`_mm256_cvtph_ps`). Most impactful at `ctx ≥ 1024`.

### E. Quantization Research Roadmap
- **Supported today:** `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Priority next formats:** `Q2_K`, `Q3_K`, `IQ4_XS` (pair naturally with LUT microbenchmarks), and `INT8` KV-cache (per-head symmetric scale).
- **Quality gate:** Any quantization scheme must be measured on logit cosine similarity, max absolute error, top-1 agreement, and perplexity — never file size alone.

### F. Speculative Decoding on CPU
- **N-gram lookup / pattern cache:** Highest practical ROI on CPU because **0 extra weight memory** is read during drafting, and target verification reuses the batched prefill engine. Falls back to normal decode with negligible overhead on non-repetitive text.
- **Draft-model speculation:** Deferred for `0.6B` targets on CPU (a second model increases memory-bandwidth pressure), potentially viable later for `7B+` targets.
- **Medusa / EAGLE / MTP:** Deferred until architecture registry supports models shipping auxiliary heads.

---

## Verified Local Model Byte Breakdown (`Qwen3-0.6B-Q4_K_M.gguf`)

| Role | Format | Shape | Count | Size (MiB) | Share of Decode Read |
|---|---|---|---:|---:|---:|
| `ffn_gate` | `Q4_K` | `(1024, 3072)` | 28 | 47.25 | 12.7% |
| `ffn_up` | `Q4_K` | `(1024, 3072)` | 28 | 47.25 | 12.7% |
| `attn_q` | `Q4_K` | `(1024, 2048)` | 28 | 31.50 | 8.5% |
| `attn_output` | `Q4_K` | `(2048, 1024)` | 28 | 31.50 | 8.5% |
| `ffn_down` | `Q4_K` | `(3072, 1024)` | 14 | 23.62 | 6.3% |
| `attn_k` | `Q4_K` | `(1024, 1024)` | 28 | 15.75 | 4.2% |
| `attn_v` | `Q4_K` | `(1024, 1024)` | 14 | 7.88 | 2.1% |
| `ffn_down` | `Q6_K` | `(3072, 1024)` | 14 | 34.45 | 9.3% |
| `attn_v` | `Q6_K` | `(1024, 1024)` | 14 | 11.48 | 3.1% |
| `output.weight` | `Q6_K` | `(1024, 151936)` | 1 | **121.71** | **32.7%** |
| Norms | `F32` | 1D | 113 | 0.25 | <0.1% |
| `token_embd` | `Q4_K` | `(1024, 151936)` | 1 | 83.46 | lookup (1 row/tok) |

**Implication:** Every single decode token streams **`372.39 MiB`** of weights (`250.68 MiB` transformer body + `121.71 MiB` `output.weight`). On prefill, `output.weight` is read **once**; beating `llama.cpp` on prefill therefore centers on eliminating redundant reads of the `250.68 MiB` transformer body (`204.75 MiB` `Q4_K` + `45.93 MiB` `Q6_K`).
