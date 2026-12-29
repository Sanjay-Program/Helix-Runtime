# CPU Compatibility Matrix (Helix Runtime 4.0)

| Architecture / ISA | Backend Enum | Detection | Status | Notes |
|---|---|---|---|---|
| **Generic x86-64 (scalar)** | `HELIX_BACKEND_SCALAR` | Always enabled | **PASS** (tested on Intel i3-1125G4) | Reference fallback |
| **Intel AVX2 + FMA** | `HELIX_BACKEND_AVX2_F32` / `AVX2_I8` | CPUID + XCR0 | **PASS** (tested on Intel i3-1125G4) | Isolated TU |
| **Intel AVX-512F/BW/VL/VNNI** | `HELIX_BACKEND_AVX512_VNNI` | CPUID + XCR0 (`ZMM` OS state) | **PASS** (tested on Intel i3-1125G4) | `p16` repacked engine |
| **AMD Zen / Zen4 / Zen5** | Runtime x86-64 dispatch | CPUID + XCR0 | **NOT TESTED** | Never assumes Intel-only flags |
| **ARM64 generic (scalar)** | `HELIX_BACKEND_SCALAR` | Portable C17 | **NOT TESTED** | No ARM64 host available |
| **ARM64 NEON** | `HELIX_BACKEND_ARM_NEON` | `getauxval(AT_HWCAP)` | **NOT WIRED / NOT TESTED** | K-quant NEON kernels planned |
| **ARM64 SVE** | `HELIX_BACKEND_ARM_SVE` | `getauxval(AT_HWCAP)` | **NOT WIRED / NOT TESTED** | Planned |
| **GPU (CUDA / Metal / ROCm)** | — | — | **NOT APPLICABLE** | CPU-only runtime |

*Rule:* Hardware not physically executed is strictly marked **`NOT TESTED`**.
