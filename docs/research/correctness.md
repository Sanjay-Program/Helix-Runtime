# Correctness

This page lists what has been checked, how, and what the checks do not prove.

## Verified reference comparisons

### TinyStories byte-GPT

- Checkpoint: `holland202/tiny-stories-1m@c98f8cb`,
  SHA-256 `c911bfa713a5597133170789a8029b73eba354f9bf5d4175a0d32666d5c28c16`.
- Reference: pinned `gpt.py` with CPU PyTorch 2.15.0 and `safetensors`.
- Prompts: 3-byte English, 16-byte English, punctuation/newline, Tamil plus
  emoji, and a 255-byte near-context-limit input.
- Compare: prefill logits plus up to eight cached decode steps per prompt.
- Result: 5/5 token sequences exact, 38/38 greedy tokens, 190/190 top-5 sets,
  max absolute error `1.7166138e-5`, mean absolute error `2.0393485e-6`,
  cosine similarity `0.999999999999929`.
- Test gate: absolute error ≤ `1e-4`, exact greedy agreement.

### SmolLM-135M Llama F32

- Checkpoint: `HuggingFaceTB/SmolLM-135M@1d46172`,
  SHA-256 `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093`.
- Reference: pinned Hugging Face Transformers F32 CPU run.
- Tokenizer: 12 fixtures including digits, contractions, whitespace, Tamil,
  emoji, other scripts, and special tokens; exact encode/decode parity.
- Compare: 4 prompts × prefill + up to 4 cached greedy steps, 53 full-vocabulary
  logit vectors.
- Result: max absolute error `1.0299683e-4`, mean absolute error
  `6.5944559e-6`, top-1 `53/53`.
- Test gate: absolute error ≤ `2e-4`, exact token IDs and greedy choices.

### SmolLM Q8

- Same reference, native row-wise INT8 weights with F32 scales/norms.
- Result: 48/53 logit top-1 matches, max absolute error `11.769022`, mean
  absolute error `0.40602298`, prompt perplexity 32.7261 vs 30.4823 F32
  (+7.36%), 16/16 greedy continuation steps.
- This is a limited smoke evaluation, not a broad held-out quality claim.

## Unit and robustness tests

- `tests/test_tensor.c`: dense operations, views, reshape, transpose, slice,
  sparse metadata.
- `tests/test_public_api.c`: version, error strings, SIMD detection, aligned
  allocation, vector metadata, invalid argument handling, graph basics.
- `tests/test_memory.c`, `tests/test_thread.c`: allocator, workspace, thread
  pool basics.
- `tests/test_gemm.c`: GEMV/GEMM dispatch against scalar references.
- `tests/test_graph.c`, `tests/test_universal.c`: graph operations and
  autograd/optimizer helpers.
- `tests/test_quant.c`: quantization and packing helpers.
- `tests/test_model.c`: BDM1 fixture lifecycle and `.bdna` graph save/load.
- `tests/test_safetensors.c`: malformed/truncated headers, duplicate names,
  wrong dtype, bad offsets, overflowing shapes, missing tensors, non-finite
  values, budget rejection.
- `tests/test_tree.c`, `tests/test_scikit.c`, `tests/test_cv.c`.
- `tests/test_python_external_model.py`: Python `ctypes` model and tokenizer
  API with the external TinyStories fixture.

## Gaps

- No fuzz campaign and no allocation-failure injection suite.
- Debug/ASan CTest historically passed 12/16; leaks and a GBDT out-of-bounds
  read remain open. In this checkout's host the ASan toolchain could not link.
- Sanitizer coverage is not part of CI.
- Generic tensor shape arithmetic is not fully overflow/negative checked.
- Graph loader bounds need hardening.
- Non-AVX2 and ARM hosts were not available for full fallback testing.
- Q8 quality is measured on one checkpoint and a small prompt set only.
