# Helix Runtime Documentation

Welcome to the documentation hub for **Helix Runtime** — a native C17 CPU inference engine for quantized large language models (`GGUF`, `Q4_K`/`Q6_K`, AVX2 & AVX-512 VNNI).

## Getting Started
- [README / Quickstart](../README.md)
- [Installation Guide](guides/installation.md)
- [Building from Source](development/BUILDING.md)
- [First Inference](guides/first-inference.md)
- [Python Integration](guides/python-integration.md)

## Architecture & Engine Design
- [Helix 3.4 Multi-Model Architecture](helix34_architecture.md)
- [Helix 3.0–3.3 Architecture Notes](architecture/helix_3_architecture.md)
- [Hardware & Kernel Dispatch](performance/kernel_dispatch.md)
- [Memory Engine & Dynamic KV-Cache](helix34_memory_analysis.md)
- [Quantization Format Support](quantization/format_support.md)

## Performance & Numerical Evidence
- [Helix 3.4 Performance Report](helix34_performance_report.md)
- [Helix 3.2/3.3 vs `llama.cpp`](performance/helix_vs_llamacpp.md)
- [Benchmark Methodology](performance/benchmark_methodology.md)
- [Numerical Validation (Helix 3.4)](helix34_numerical_validation.md)
- [100-Case Parity Investigation (Helix 3.3)](research/numerical_parity_helix33.md)
- [Competitive Landscape](research/competitive_landscape.md)

## Models & Compatibility
- [Multi-Model Compatibility Matrix (`0.6B`, `1.7B`, `4B`)](helix34_model_compatibility.md)
- [Legacy Model Compatibility (`TinyStories`, `SmolLM-135M`)](architecture/MODEL_COMPATIBILITY.md)

## Development, Security & Audits
- [Release & Versioning Process](development/release-process.md)
- [Testing](development/TESTING.md)
- [Security Policy](../SECURITY.md)
- [Threat Model](security/threat-model.md)
- [Runtime Safety Notes](security/runtime_safety.md)
- [Initial Repository Audit](audit/INITIAL_REPOSITORY_AUDIT.md)

## Legal, IP & Acquisition
- [Licensing Strategy](legal/LICENSING.md)
- [IP Ownership & Provenance](legal/IP_OWNERSHIP.md)
- [Dependency Inventory](legal/DEPENDENCY_INVENTORY.md)
- [Contributor Policy](legal/CONTRIBUTOR_POLICY.md)
- [Trademark Policy](legal/TRADEMARK_POLICY.md)
- [SPDX 2.3 SBOM](legal/SBOM.spdx.json)
- [Acquisition Overview](business/acquisition-overview.md)
- [Technical Due Diligence](business/technical-due-diligence.md)
- [Commercial Overview](business/commercial-overview.md)
