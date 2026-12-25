# GitHub repository setup and discoverability

This file records recommended repository settings. It does **not** claim that
any GitHub setting was changed.

## Current state

- Existing repository URL: `https://github.com/Sanjay-Program/Helix-Runtime`
- Project name in code and docs: **BDNA**
- Recommendation: rename the repository to `BDNA` (or `bdna`) if the owner
  wants the project name and URL to match. Until then, links in the repo keep
  the existing URL. After a rename, update:
  - `CITATION.cff`
  - `README.md` badge and links
  - `.github/ISSUE_TEMPLATE/config.yml`
  - `python/setup.py` metadata

## Recommended repository identity

- **Best repository name:** `BDNA` (or lowercase `bdna`).
- **Short tagline:** "Experimental native C17 runtime for neural-network and
  transformer inference on the CPU."
- **GitHub description (About):**
  > Experimental native C17 runtime for neural-network and transformer
  > inference on the CPU. Tensor and graph execution, runtime SIMD dispatch,
  > strict model loaders, KV-cache decode, and reference-verified TinyStories
  > and SmolLM-135M paths.
- **GitHub About text (short):**
  > Experimental native C17 inference runtime: tensors, graphs, CPU SIMD,
  > KV cache, and reference-verified small-model execution.
- **SEO title (for a project page):**
  > BDNA — Native C17 Neural Network and LLM Inference Runtime
- **SEO meta description:**
  > BDNA is an experimental C17 runtime for CPU neural-network inference with
  > tensors, graph execution, AVX2/NEON dispatch, strict Safetensors loading,
  > KV-cache decoding, and reference-verified TinyStories and SmolLM-135M
  > support. Experimental; not production serving.

## GitHub topics

Recommended topics (only those that match actual functionality):

`c`, `c17`, `machine-learning`, `inference-engine`, `neural-network`,
`tensor`, `cpu-inference`, `simd`, `avx2`, `transformer`,
`language-model`, `systems-programming`, `safetensors`, `llm-inference`

Optional if accurate at the time: `kv-cache`, `neon`.

Do not add topics for GPUs, CUDA, Metal, serving, distributed training, or
arbitrary LLM compatibility. Those are not implemented.

## Keyword clusters

Use terms naturally in headings and first paragraphs; do not keyword-stuff.

| Cluster | Natural phrases |
|---|---|
| Language/runtime | native C runtime, C17 inference engine, CPU inference engine, systems programming |
| Model work | neural network inference, transformer inference, language model runtime, KV cache, GPT inference in C |
| Compute | SIMD inference, AVX2 kernels, NEON kernels, tensor computation in C |
| Formats/build | Safetensors loader, model loader, lightweight C library, CMake |
| Verification | reference-parity inference, reproducible CPU benchmarks |

## README heading structure

Current README headings:

1. What BDNA does
2. Why BDNA exists
3. Project status
4. Feature overview
5. Architecture
6. Supported operations
7. Supported model formats
8. Hardware backends
9. Installation
10. Build from source
11. First inference example
12. Python integration
13. Benchmark methodology
14. Measured performance
15. Correctness and parity
16. Repository layout
17. Documentation
18. Testing
19. Troubleshooting
20. Known limitations
21. Roadmap
22. Contributing
23. Security
24. License
25. Citation

## Social preview text

> **BDNA** — experimental native C17 runtime for CPU inference.
> Tensors, graphs, SIMD dispatch, KV cache. Two reference-verified small-model
> paths. Honest benchmarks. Not production-ready.

Design specification:

- Dark neutral background, monospaced type, one accent color.
- Show `BDNA` large and a small one-line subtitle.
- No fake metrics, no "fastest", no star counts, no GPU imagery.
- 1280×640 px, high contrast, readable at small size.

## GitHub About section text

Use the short About text above. Leave the website field empty unless a real
project page exists. Do not enable features that imply support (for example a
"Production ready" topic).

## Discussion categories (if Discussions are enabled)

- Announcements
- General
- Ideas
- Show and tell
- Q&A
- Build and platforms
- Benchmarks and measurements

## Steps requiring maintainer action

These are manual GitHub settings; no tool in this repository changed them.

1. Rename the repository (optional but recommended).
2. Paste the description and topics in **About**.
3. Upload the social preview image.
4. Enable **Private vulnerability reporting** under Security settings.
5. Enable Discussions and create the categories above if desired.
6. Confirm the CI workflow runs and the badge is green.
7. Review the generated issue/PR templates in `.github/`.
8. Rotate the exposed PAT and reset the remote URL (see security finding in
   `docs/AUDIT_2026-12-25.md`).
