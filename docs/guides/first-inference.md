# First inference

BDNA does not ship model weights. You must obtain a pinned checkpoint and
verify its revision and SHA-256 before running.

## Option 1: TinyStories byte-GPT (F32 Safetensors)

Pinned checkpoint: `holland202/tiny-stories-1m` at
`c98f8cbf60000d9127ae351370ecabf0d9b0e0e2`.
SHA-256: `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`.
Weights license: CDLA-Sharing-1.0. Reference `gpt.py` license: MIT.

```c
#include "bdna_model.h"
#include <stdio.h>

int main(void) {
    bdna_model_config_t config;
    if (bdna_model_config_tinystories_byte_gpt(&config) != BDNA_OK) return 1;
    config.memory_limit_bytes = 32ull * 1024ull * 1024ull;

    bdna_model_t* model = NULL;
    char error[192];
    bdna_status_t status = bdna_native_model_load_safetensors_ex(
        "/path/to/model.safetensors", &config, &model,
        error, sizeof(error));
    if (status != BDNA_OK) {
        fprintf(stderr, "load failed (%s): %s\n", bdna_strerror(status), error);
        return 1;
    }

    bdna_model_tokenizer_t* tok = bdna_model_tokenizer_byte_level_create();
    if (!tok) { bdna_model_destroy(model); return 1; }

    const char* prompt = "Once upon a time";
    int prompt_ids[256];
    size_t prompt_count = 0;
    status = bdna_model_tokenizer_encode(
        tok, prompt, prompt_ids, 256, &prompt_count);
    if (status != BDNA_OK) { /* clean up */ }

    /* Reset before an unrelated prompt. */
    bdna_model_reset(model);
    status = bdna_model_prefill(model, prompt_ids, prompt_count);

    bdna_generation_config_t gen = {
        .temperature = 0.0f, .top_k = 0, .top_p = 1.0f,
        .max_new_tokens = 32, .seed = 1
    };
    int output_ids[32];
    size_t output_count = 0;
    if (status == BDNA_OK) {
        status = bdna_model_generate(
            model, tok, prompt_ids, prompt_count, &gen,
            output_ids, 32, &output_count);
    }

    char* text = NULL;
    if (status == BDNA_OK) {
        bdna_model_tokenizer_decode(tok, output_ids, output_count, &text);
        printf("%s\n", text ? text : "");
        bdna_model_string_free(text);
    }

    bdna_model_tokenizer_destroy(tok);
    bdna_model_destroy(model);
    return status == BDNA_OK ? 0 : 1;
}
```

Compile against the built library:

```bash
cc -std=c17 -Iinclude /tmp/first_inference.c \
  build/libbdna.a -lpcre2-8 -lpthread -lm -o /tmp/first_inference
/tmp/first_inference
```

Expected historical output for a 96-byte greedy continuation is recorded in
`docs/benchmarks/RESULTS.md`. It is a smoke demonstration, not a quality
evaluation.

## Option 2: SmolLM-135M Llama (F32 or Q8)

Pinned checkpoint: `HuggingFaceTB/SmolLM-135M` at
`1d461723eec654e65efdc40cf49301c89c0c92f4`.
SHA-256: `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093`.
License: Apache-2.0.

You need the matching `config.json` and tokenizer files. The C API:

```c
bdna_model_config_t config;
bdna_model_config_init(&config);
bdna_model_config_load("/path/to/config.json", &config);

bdna_model_t* model = NULL;
char error[192];
bdna_status_t status = bdna_native_model_load_safetensors_ex(
    "/path/to/model.safetensors", &config, &model, error, sizeof(error));
```

Tokenizer:

```c
bdna_model_tokenizer_t* tok =
    bdna_model_tokenizer_load_huggingface("/path/to/tokenizer.json");
```

Q8 load:

```c
bdna_native_model_load_safetensors_q8_ex(
    "/path/to/model.safetensors", &config, &model, error, sizeof(error));
```

Generate with the same `bdna_model_generate` call.

## Option 3: Python

```python
from bdna import NativeModel, NativeTokenizer, GenerationConfig

tok = NativeTokenizer.byte_level()
prompt = tok.encode("Once upon a time")

with NativeModel.tinystories("/path/to/model.safetensors") as model:
    gen = GenerationConfig(temperature=0.0, top_k=0, top_p=1.0,
                           max_new_tokens=32, seed=1)
    out = model.generate(tok, prompt, gen)
    print(tok.decode(out))
```

Set `BDNA_LIBRARY_PATH` to the built `libbdna.so` and `PYTHONPATH` to
`python/`.

## Troubleshooting

| Symptom | Check |
|---|---|
| `Unable to load ...` with corrupt error | Revision, SHA-256, exact tensor set and shapes |
| Budget rejection | Raise `memory_limit_bytes` or reduce context length |
| Context overflow | Prompt + generated tokens must fit `context_length` |
| `Failed to encode` | Tokenizer JSON must match the supported ByteLevel pipeline |
| Python import warning | `BDNA_LIBRARY_PATH` points to a valid shared library |
