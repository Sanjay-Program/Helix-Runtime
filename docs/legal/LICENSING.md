# Licensing & IP Strategy

> **Disclaimer:** This document is an engineering and IP-hygiene reference, **not legal advice**. Engage qualified IP counsel prior to any commercial licensing, dual-licensing, or acquisition transaction.

## 1. Current Open-Source License
- **License:** MIT License (`SPDX-License-Identifier: MIT`). See [LICENSE](../../LICENSE).
- **Existing copyright line:** `Copyright (c) 2026 BehaviorDNA` (preserved unchanged).
- **Scope:** Original source code, headers, tests, scripts, benchmarks, and documentation in this repository.
- **Unchanged license guarantee:** No license change or restrictive relicensing has been applied.

## 2. Rights & Limitations Under MIT
- Anyone may use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the **currently released** MIT version, provided the copyright and permission notice are preserved.
- Existing MIT releases **cannot be retroactively revoked** for recipients who already obtained them under MIT.

## 3. Dual-Licensing, Proprietary Extensions & Acquisition Options
1. **Proprietary extensions / enterprise modules:** The copyright holder may release *future* separate modules (e.g., proprietary server runtime, NUMA scheduler, custom ASIC kernels, or enterprise support) under a commercial license while keeping the core MIT runtime open.
2. **Dual-licensing:** Only the copyright holder of *all* code included in a release (or code covered by an explicit CLA/assignment) may offer new versions under an additional commercial license. Because Git history shows a single commit author (`Sanjay-Program`), once the `BehaviorDNA` ↔ Sanjay Murugadoss ownership confirmation is executed, clean single-owner rights exist for future relicensing or assignment.
3. **Whole-project IP assignment (acquisition):** An acquirer can acquire copyright to the original codebase, trademark rights, domain/repository control, and exclusive rights to future versions — while recognizing that prior commits already published under MIT remain publicly usable under MIT.

## 4. Separating Original Code from Third-Party Dependencies
- **No bundled third-party C source files.**
- Only runtime link dependency: system `libpcre2-8` (`BSD-3-Clause`, permissive, commercial-friendly).
- `llama.cpp` / GGML are **never linked** and exist solely as external reference binaries for benchmarking/parity.
- Model weights (e.g., Qwen3 GGUF) are **never redistributed** and carry their own upstream licenses.

## 5. Required Legal Documents Before Acquisition
1. Signed entity/author copyright confirmation (`BehaviorDNA` ↔ Sanjay Murugadoss).
2. Clean-room provenance statement confirming GGUF/K-quant code in `src/gguf/` was independently written from public format specs.
3. Patent/third-party encumbrance disclosure and employment/IP assignment review (confirming no employer/university IP claim over the code).
4. Executed contributor assignment agreement / DCO for any future external contributors.
5. Formal IP Asset Purchase Agreement (APA) / Technology License Agreement reviewed by counsel.
