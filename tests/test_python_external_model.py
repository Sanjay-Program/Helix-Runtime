#!/usr/bin/env python3
"""Exercise the public ctypes API against the real external checkpoint."""
import argparse
import math

from bdna import GenerationConfig, NativeModel, NativeTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()

    with NativeTokenizer.byte_level() as tokenizer:
        try:
            NativeModel.tinystories(args.weights + ".missing")
        except RuntimeError as error:
            if "unable to open checkpoint" not in str(error):
                raise AssertionError(
                    f"Native loader diagnostic was lost: {error}"
                ) from error
        else:
            raise AssertionError("Missing checkpoint was unexpectedly accepted")

        with NativeModel.tinystories(args.weights) as model:
            for text in ("", "Hello, world!", "தமிழ் 😀"):
                expected = list(text.encode("utf-8"))
                token_ids = tokenizer.encode(text)
                if token_ids != expected or tokenizer.decode_bytes(token_ids) != \
                        text.encode("utf-8"):
                    raise AssertionError(f"Byte tokenizer mismatch for {text!r}")

            model.reset()
            model.prefill(tokenizer.encode("Once upon a time"))
            first_logits = model.get_logits()
            if len(first_logits) != 256 or not all(
                    math.isfinite(x) for x in first_logits):
                raise AssertionError("Native Python binding returned invalid logits")

            greedy = GenerationConfig(0.0, 0, 1.0, 8, 42)
            model.reset()
            first_generation = model.generate(
                tokenizer, tokenizer.encode("Once upon a time"), greedy
            )
            model.reset()
            second_generation = model.generate(
                tokenizer, tokenizer.encode("Once upon a time"), greedy
            )
            if first_generation != second_generation or len(first_generation) != 8:
                raise AssertionError("Greedy generation is not deterministic")

            model.reset()
            model.prefill(tokenizer.encode("different prompt"))
            model.reset()
            model.prefill(tokenizer.encode("Once upon a time"))
            reset_logits = model.get_logits()
            if reset_logits != first_logits:
                raise AssertionError("Model reset leaked state between prompts")

        try:
            model.reset()
        except RuntimeError as error:
            if "closed" not in str(error):
                raise AssertionError(f"Closed handle error was unclear: {error}") from error
        else:
            raise AssertionError("Closed model accepted an operation")

        try:
            tokenizer.encode("closed")
        except RuntimeError as error:
            if "closed" not in str(error):
                raise AssertionError(f"Closed handle error was unclear: {error}") from error
        else:
            raise AssertionError("Closed tokenizer accepted an operation")
    print("Python ctypes pretrained load, byte tokenizer, logits, reset, and generation PASSED")


if __name__ == "__main__":
    main()
