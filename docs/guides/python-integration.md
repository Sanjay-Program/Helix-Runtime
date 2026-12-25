# Python integration

The Python package lives in `python/bdna/__init__.py`. It loads `libbdna.so`
through `ctypes` and declares argument types for the C functions it calls.

## Setup

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBDNA_BUILD_TESTS=OFF
cmake --build build --target bdna_shared -j"$(nproc)"
export BDNA_LIBRARY_PATH="$PWD/build/libbdna.so"
export PYTHONPATH="$PWD/python:$PYTHONPATH"
```

The loader checks `BDNA_LIBRARY_PATH` first, then
`python/../../build/libbdna.so`, then falls back to `libbdna.so` on the system
loader path. If loading fails, the module prints a warning and sets `_bdna` to
`None`.

## Model and tokenizer

```python
from bdna import NativeModel, NativeTokenizer, GenerationConfig

# TinyStories byte-level path
tok = NativeTokenizer.byte_level()
with NativeModel.tinystories("/path/to/model.safetensors") as model:
    prompt_ids = tok.encode("Once upon a time")
    gen = GenerationConfig(0.0, 0, 1.0, 32, 1)
    output_ids = model.generate(tok, prompt_ids, gen)
    print(tok.decode(output_ids))

# SmolLM Llama path
tok2 = NativeTokenizer.from_huggingface("/path/to/tokenizer.json")
with NativeModel("/path/to/config.json", "/path/to/model.safetensors") as model2:
    prompt_ids = tok2.encode("Hello, world!")
    logits = None
    model2.reset()
    model2.prefill(prompt_ids)
    logits = model2.get_logits()
    next_id = model2.decode(max(range(len(logits)), key=logits.__getitem__))
    print(tok2.decode([next_id]))
```

`NativeModel` and `NativeTokenizer` support context-manager cleanup and raise
`RuntimeError` after `close()`.

`GenerationConfig` maps to:

| Python field | C field |
|---|---|
| `temperature` | `float temperature` |
| `top_k` | `int top_k` |
| `top_p` | `float top_p` |
| `max_new_tokens` | `int max_new_tokens` |
| `seed` | `unsigned int seed` |

## Tensor and graph example

```python
import bdna

bdna.init_runtime(num_threads=2)
alloc = bdna.BDNAAllocator(1024 * 1024)
g = bdna.Graph(alloc)
x = g.value(shape=[2, 2], name="x")
w = g.value(shape=[2, 2], name="w")
b = g.value(shape=[2], name="b")
out = g.linear(x, w, b)
g.compute()
print(out.tensor().to_list())
bdna.shutdown_runtime()
```

## Other exported classes

`Tensor`, `Value`, `Graph`, `BDNAAllocator`, `SGD`, `Adam`, `AMPScaler`,
`DistributedDataParallel`, `BoundingBox`, `Tracker`, `KMeans`,
`KNeighborsClassifier`, `GradientBoostingClassifier`, `IsolationForest`,
`Dataset`, `DataLoader`, `ModelConfig`, `GenerationConfig`, `NativeModel`,
`NativeTokenizer`.

These mirror the C API, including experimental helpers. Not all are covered by
Python tests.

## ABI notes

- Struct layouts (`ModelConfig`, `GenerationConfig`, `bdna_tensor_struct`,
  `BBoxStruct`) are manually synchronized with C headers. There is no version
  negotiation or ABI check.
- Keep the Python wrapper and the shared library from the same commit.
- `DataLoader` callback lifetime relies on Python references; do not drop the
  loader before iteration finishes.
- Do not call one `NativeModel` from several threads concurrently.

## Tested path

`tests/test_python_external_model.py` is registered as
`external_model_python_api` when `BDNA_TINYSTORIES_MODEL` is configured. It
loads the shared library through `BDNA_LIBRARY_PATH` and checks model and
tokenizer operations.
