# Tokenizer Support

## Supported paths

- TinyStories uses identity UTF-8 byte mapping for IDs 0–255.
- The pinned SmolLM tokenizer is a tested Hugging Face byte-level BPE path with
  the supported pretokenizer pipeline, byte-to-Unicode mapping, ranked merges,
  special tokens, and UTF-8 decode. PCRE2 is required for its pretokenizer.
- The C tokenizer exposes load, encode, decode, vocabulary-backed IDs, and
  destroy functions. The Python wrapper calls the native API.

Phase 3's SmolLM reference fixtures include empty text, whitespace, newlines,
punctuation, digits, Unicode scripts, emoji, contractions, and special tokens.
They compare IDs to the pinned Transformers tokenizer and test decode
round-trips.

## Unsupported and unverified

This is not a general tokenizer.json implementation. Unigram/SentencePiece,
arbitrary normalizers/pretokenizers, added-token semantics beyond the tested
subset, streaming tokenization, and generic invalid-UTF-8 policy are not
established. Do not silently fall back to byte tokenization when a tokenizer
configuration is unsupported.

Tokenizer memory is separately owned and is not included in the model's
configured memory budget or model memory statistics. A future model boundary
should continue to make tokenizer ownership explicit rather than embedding
tokenization in transformer execution.
