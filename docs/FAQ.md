# FAQ

### What is BDNA?

An experimental native C17 library for tensor/graph computation and
transformer inference on the CPU.

### Is BDNA production-ready?

No. It has no serving layer, request scheduler, batching, accelerator backend,
or general model support. It is suitable for research, learning, and
experiments.

### Which models work today?

Two exact pretrained checkpoints are reference-verified:

- `holland202/tiny-stories-1m` byte-GPT, F32, via the exact TinyStories adapter.
- `HuggingFaceTB/SmolLM-135M` Llama, F32 and opt-in Q8, via the Llama adapter.

Other files in the same format are not automatically supported. See
[MODEL_COMPATIBILITY.md](architecture/MODEL_COMPATIBILITY.md).

### Does BDNA support GGUF, ONNX, CUDA, Metal, or mobile?

No. GGUF is not implemented. ONNX parsing exists but execution is not verified.
CUDA/Metal options and enum values are stubs. No mobile or Windows support is
tested.

### Why is PCRE2 required?

The Hugging Face byte-level BPE tokenizer adapter uses PCRE2 for its
pretokenizer. CMake requires the 8-bit PCRE2 development files at configure
time even if you do not run that adapter.

### Why is the release version 0.1.0-experimental when the code says 2.0.0?

The `2.0.0` string reflects the internal phase/version label. For a first
public release, `0.1.0-experimental` describes the maturity more honestly. The
maintainer must align the version metadata before tagging. See the
[audit](AUDIT_2026-12-25.md).

### Why is the GitHub repository called Helix-Runtime?

That is the existing repository name. BDNA is the project name used in the
code, headers, and documentation. Renaming the repository requires maintainer
action. Links currently keep the existing URL.

### Is BDNA faster than PyTorch or llama.cpp?

In the one measured TinyStories comparison, BDNA had faster cached decode and
lower process RSS than a one-thread CPU PyTorch path, while PyTorch was faster
at longer-prompt prefill. No fair, parity-validated comparison against
llama.cpp, ONNX Runtime, vLLM, or OpenVINO exists. Results depend on host,
compiler, model, and workload.

### Can I use one model from multiple threads?

Model execution mutates KV cache, scratch, logits, and RNG state. The context
API separates per-context allocations, but concurrency has not been
stress-tested. Use separate model objects or external serialization unless you
verify isolation for your workload.

### Why does `bdna_tensor_free` not release memory?

Tensors from `bdna_tensor_create` use the thread-local workspace. Release
happens on workspace reset or arena destruction. `bdna_tensor_free` is kept as
a legacy no-op for compatibility.

### Where are the weights?

They are not in the repository. Download the pinned revisions, verify their
SHA-256, and keep them outside the worktree. Check the model card license.

### How do I cite BDNA?

See [CITATION.cff](../CITATION.cff). BDNA has not been peer reviewed or
published.

### How do I report a security issue?

Follow [SECURITY.md](../SECURITY.md). Do not open a public issue.
