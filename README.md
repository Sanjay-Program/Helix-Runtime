# Helix-Runtime

Helix-Runtime (BDNA) is an experimental native C17 AI/ML runtime. Its components
have different implementation and verification levels; it is not claimed to
replace established frameworks or to be production-ready. See the
[implementation inventory](docs/architecture/IMPLEMENTATION_INVENTORY.md) for
evidence-backed subsystem status.

## Verified pretrained inference

The native inference path has been compared with the pinned PyTorch
implementation of one pretrained model:

| Model | Format / precision | Architecture and tokenizer | Reference result |
|---|---|---|---|
| `holland202/tiny-stories-1m` (`c98f8cb`) | Safetensors / F32 | Tiny byte-level GPT; UTF-8 bytes map directly to 256 token IDs | 5 prompts and 5 cached decode steps matched greedy top-1; maximum absolute logit difference `1.72e-5` |

This narrow adapter is experimental: it does not imply support for Llama,
GGUF, BPE, SentencePiece, quantized weights, multilingual language quality,
batching, or production serving. The reference checkpoint and its
`gpt.py` must be supplied outside this repository. See the
[model compatibility report](docs/architecture/MODEL_COMPATIBILITY.md) and
[measured benchmark results](docs/benchmarks/RESULTS.md).

## Quick Start
```bash
# Build the core library and tests (model weights stay outside the repository)
cmake -S . -B build -DBDNA_BUILD_TESTS=ON -DBDNA_BUILD_BENCHMARKS=ON
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

## Python API Example (Training Loop)
```python
import bdna

bdna.init_runtime(num_threads=4)
allocator = bdna.BDNAAllocator(1024 * 1024 * 10)
g = bdna.Graph(allocator)

x = g.value(shape=[2, 2], name="x")
w = g.value(shape=[2, 2], name="w")
b = g.value(shape=[2], name="b")

out = g.linear(x, w, b)
# ... build loss ...

opt = bdna.SGD(params=[w, b], lr=0.01)

# Training Step
opt.zero_grad(g)
g.compute()
g.backward(loss)
opt.step(g)

bdna.shutdown_runtime()
```

## Licensing

See the repository [LICENSE](LICENSE). The TinyStories test checkpoint has a
separate CDLA-Sharing-1.0 license; see its
[pinned model card](https://huggingface.co/holland202/tiny-stories-1m/tree/c98f8cbf60000d9127ae351370ecabf0d9b0e0e2).
