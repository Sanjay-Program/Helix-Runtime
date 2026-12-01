#!/usr/bin/env python3
"""Compare BDNA TinyStories logits with the pinned model's independent PyTorch code."""
import argparse
import importlib.util
import math
import os
import struct
import subprocess
import sys
import tempfile

try:
    import torch
    from safetensors.torch import load_file
except ImportError as error:
    print(f"Reference dependencies unavailable: {error}", file=sys.stderr)
    raise SystemExit(77)


PROMPTS = [
    "Hi!",
    "Once upon a time",
    "Hello, world!\n",
    "Tamil: தமிழ்; emoji: 😀",
    "a" * 255,
]
VOCABULARY_SIZE = 256


def load_reference(reference_dir, weights):
    source_path = os.path.join(reference_dir, "gpt.py")
    spec = importlib.util.spec_from_file_location("tiny_stories_gpt", source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load reference model code: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.GPT(128, 5, 4)
    model.load_state_dict(load_file(weights, device="cpu"))
    model.eval()
    return model


def read_native_results(binary, weights, prompts):
    with tempfile.NamedTemporaryFile() as output:
        result = subprocess.run(
            [binary, weights, output.name, *prompts],
            check=False,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", "replace"))
        output.seek(0)
        data = output.read()

    results = []
    offset = 0
    for prompt in prompts:
        if len(prompt.encode("utf-8")) > 256:
            raise ValueError("Reference prompt exceeds TinyStories' 256-byte context")
        (token_count,) = struct.unpack_from("=I", data, offset)
        offset += struct.calcsize("=I")
        token_ids = list(struct.unpack_from(f"={token_count}i", data, offset))
        offset += struct.calcsize(f"={token_count}i")
        logits = list(struct.unpack_from(f"={VOCABULARY_SIZE}f", data, offset))
        offset += struct.calcsize(f"={VOCABULARY_SIZE}f")
        (first_token,) = struct.unpack_from("=i", data, offset)
        offset += struct.calcsize("=i")
        (decode_count,) = struct.unpack_from("=I", data, offset)
        offset += struct.calcsize("=I")
        decoded_steps = []
        for _ in range(decode_count):
            decoded_logits = list(struct.unpack_from(
                f"={VOCABULARY_SIZE}f", data, offset
            ))
            offset += struct.calcsize(f"={VOCABULARY_SIZE}f")
            (decoded_token,) = struct.unpack_from("=i", data, offset)
            offset += struct.calcsize("=i")
            decoded_steps.append((decoded_logits, decoded_token))
        results.append((token_ids, logits, first_token, decoded_steps))
    if offset != len(data):
        raise ValueError("Native parity harness returned unexpected trailing bytes")
    return results


def metrics(reference, actual):
    differences = [abs(float(a) - float(r)) for r, a in zip(reference, actual)]
    reference_norm = math.sqrt(sum(float(value) ** 2 for value in reference))
    actual_norm = math.sqrt(sum(float(value) ** 2 for value in actual))
    dot = sum(float(r) * float(a) for r, a in zip(reference, actual))
    max_relative = max(
        (difference / abs(float(reference[i]))
         for i, difference in enumerate(differences)
         if abs(float(reference[i])) > 1e-6),
        default=0.0,
    )
    reference_order = sorted(range(len(reference)), key=reference.__getitem__, reverse=True)
    actual_order = sorted(range(len(actual)), key=actual.__getitem__, reverse=True)
    return {
        "max_abs": max(differences, default=0.0),
        "mean_abs": sum(differences) / max(1, len(differences)),
        "max_relative": max_relative,
        "cosine": dot / (reference_norm * actual_norm)
        if reference_norm and actual_norm else 0.0,
        "top1": reference_order[0] == actual_order[0],
        "top5": sum(token in actual_order[:5] for token in reference_order[:5]),
        "mismatches": sum(
            not math.isclose(float(r), float(a), rel_tol=0.0, abs_tol=0.0)
            for r, a in zip(reference, actual)
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--max-absolute-tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = load_reference(args.reference_dir, args.weights)
    native_results = read_native_results(args.binary, args.weights, PROMPTS)
    passed = True
    reference_values = []
    actual_values = []
    top1_matches = 0
    top5_matches = 0
    token_matches = 0
    total_steps = 0
    with torch.inference_mode():
        for prompt, native in zip(PROMPTS, native_results):
            token_ids, logits, first_token, decoded_steps = native
            expected_ids = list(prompt.encode("utf-8"))
            if token_ids != expected_ids:
                raise AssertionError(f"Byte tokenizer mismatch for {prompt!r}")

            reference_ids = torch.tensor([token_ids], dtype=torch.long)
            reference_logits = model(reference_ids)[0, -1].tolist()
            expected_first = max(range(VOCABULARY_SIZE), key=reference_logits.__getitem__)
            prompt_metrics = metrics(reference_logits, logits)
            reference_values.extend(reference_logits)
            actual_values.extend(logits)
            top1_matches += int(prompt_metrics["top1"])
            top5_matches += prompt_metrics["top5"]
            token_matches += int(first_token == expected_first)
            total_steps += 1
            passed &= (
                prompt_metrics["max_abs"] <= args.max_absolute_tolerance
                and prompt_metrics["top1"]
                and first_token == expected_first
            )

            expected_token = expected_first
            decode_error = 0.0
            for token_index, (decoded_logits, decoded_token) in enumerate(decoded_steps):
                extended_ids = torch.cat(
                    (reference_ids,
                     torch.tensor([[expected_token]], dtype=torch.long)), dim=1
                )
                reference_decoded_logits = model(extended_ids)[0, -1].tolist()
                step_metrics = metrics(reference_decoded_logits, decoded_logits)
                expected_token = max(
                    range(VOCABULARY_SIZE),
                    key=reference_decoded_logits.__getitem__,
                )
                token_agrees = decoded_token == expected_token
                reference_values.extend(reference_decoded_logits)
                actual_values.extend(decoded_logits)
                decode_error = max(decode_error, step_metrics["max_abs"])
                top1_matches += int(step_metrics["top1"])
                top5_matches += step_metrics["top5"]
                token_matches += int(token_agrees)
                total_steps += 1
                reference_ids = extended_ids
                passed &= (
                    step_metrics["max_abs"] <= args.max_absolute_tolerance
                    and step_metrics["top1"]
                    and token_agrees
                )
            print(
                f"prompt_bytes={len(expected_ids)} prefill_max_abs="
                f"{prompt_metrics['max_abs']:.8g} cached_decode_steps="
                f"{len(decoded_steps)} cached_decode_max_abs={decode_error:.8g}"
            )

    if not passed:
        raise SystemExit("TinyStories native/reference numerical parity FAILED")
    aggregate = metrics(reference_values, actual_values)
    print(
        f"logit_vectors={total_steps} compared_elements={len(reference_values)} "
        f"max_abs={aggregate['max_abs']:.8g} mean_abs={aggregate['mean_abs']:.8g} "
        f"max_relative={aggregate['max_relative']:.8g} "
        f"cosine={aggregate['cosine']:.15f} "
        f"top1={top1_matches}/{total_steps} "
        f"top5_agreement={top5_matches}/{5 * total_steps} "
        f"greedy_tokens={token_matches}/{total_steps} "
        f"unequal_float_elements={aggregate['mismatches']}"
    )
    print("TinyStories tokenizer, prefill, 8-step KV decode, and greedy parity PASSED")


if __name__ == "__main__":
    main()
