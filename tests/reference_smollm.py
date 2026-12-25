#!/usr/bin/env python3
"""Compare native SmolLM logits and cached decode to the pinned Transformers model."""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

try:
    import torch
    from safetensors.torch import load_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
except ImportError as error:
    raise SystemExit(f"SmolLM reference dependencies unavailable: {error}")


PROMPTS = (
    "Hello, world!",
    "The quick brown fox 12345.",
    "Tamil: தமிழ்; emoji: 😀",
    "<|im_start|>assistant",
)
TOKENIZER_CASES = (
    "",
    "Hello",
    "Hello, world!",
    " leading and trailing spaces  ",
    "I'll we’re 1234567890!",
    "Tamil: தமிழ்; emoji: 😀",
    "Unicode: café — 日本語 — مرحبًا",
    "emoji: 🧑🏽‍💻 🇮🇳 🌍",
    "<|im_start|>assistant<|im_end|>",
    "line one\n\tline two",
    "punctuation: !?.,;()[]{}",
    "Repeated digits: 000111222333444555",
)
DECODE_STEPS = 4
MAX_ABSOLUTE_TOLERANCE = 2e-4


def load_native(binary, weights, config, token_ids, quantized=False):
    with tempfile.NamedTemporaryFile() as output:
        command = [binary, weights, config, output.name]
        if quantized:
            command.append("--q8")
        result = subprocess.run(
            [*command, *(str(token_id) for token_id in token_ids)],
            check=False,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", "replace"))
        output.seek(0)
        data = output.read()

    if len(data) < 16:
        raise ValueError("Native Llama harness returned a truncated header")
    magic, token_count, vocabulary_size, decode_steps = struct.unpack_from(
        "<4sIII", data
    )
    if magic != b"BDLL" or token_count != len(token_ids) or decode_steps != DECODE_STEPS:
        raise ValueError("Native Llama harness returned an invalid header")
    offset = 16
    prompt_logits = []
    for _ in range(token_count):
        size = vocabulary_size * 4
        prompt_logits.append(struct.unpack_from(f"<{vocabulary_size}f", data, offset))
        offset += size
    decoded = []
    for _ in range(decode_steps):
        token_id = struct.unpack_from("<i", data, offset)[0]
        offset += 4
        logits = struct.unpack_from(f"<{vocabulary_size}f", data, offset)
        offset += vocabulary_size * 4
        decoded.append((token_id, logits))
    if offset != len(data):
        raise ValueError("Native Llama harness returned unexpected trailing bytes")
    return prompt_logits, decoded, vocabulary_size


def metrics(reference, actual):
    differences = [
        abs(float(expected) - float(observed))
        for expected, observed in zip(reference, actual)
    ]
    ref_norm = math.sqrt(sum(float(value) ** 2 for value in reference))
    actual_norm = math.sqrt(sum(float(value) ** 2 for value in actual))
    dot = sum(float(expected) * float(observed)
              for expected, observed in zip(reference, actual))
    return {
        "max_abs": max(differences, default=0.0),
        "mean_abs": sum(differences) / max(1, len(differences)),
        "cosine": dot / (ref_norm * actual_norm) if ref_norm and actual_norm else 0.0,
        "top1": max(range(len(reference)), key=reference.__getitem__) ==
                max(range(len(actual)), key=actual.__getitem__),
    }


def check_native_tokenizer(binary, library, tokenizer_path, tokenizer):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
    os.environ["BDNA_LIBRARY_PATH"] = library
    from bdna import NativeTokenizer

    python_tokenizer = NativeTokenizer.from_huggingface(tokenizer_path)
    for text in TOKENIZER_CASES:
        result = subprocess.run(
            [binary, "--tokenize", tokenizer_path, text],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        actual = [int(value) for value in result.stdout.split()]
        expected = tokenizer.encode(text, add_special_tokens=True)
        if actual != expected:
            raise AssertionError(
                f"Native tokenizer differs for {text!r}: "
                f"native={actual}, reference={expected}"
            )
        python_ids = python_tokenizer.encode(text)
        if python_ids != expected or python_tokenizer.decode(python_ids) != text:
            raise AssertionError(
                f"Python API tokenizer differs for {text!r}: "
                f"native={python_ids}, reference={expected}"
            )
    python_tokenizer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--native-q8", action="store_true")
    parser.add_argument("--report")
    args = parser.parse_args()

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(
        args.reference_dir, local_files_only=True
    )
    check_native_tokenizer(
        args.binary, args.library,
        os.path.join(args.reference_dir, "tokenizer.json"), tokenizer,
    )
    config = AutoConfig.from_pretrained(
        args.reference_dir, local_files_only=True
    )
    model = AutoModelForCausalLM.from_config(config).cpu().float().eval()
    if model.dtype != torch.float32:
        raise RuntimeError(f"Reference model has unexpected dtype: {model.dtype}")
    missing, unexpected = load_model(model, args.weights, strict=False)
    if unexpected or missing:
        raise RuntimeError(
            f"Checkpoint key mismatch: missing={missing}, unexpected={unexpected}"
        )
    if config.tie_word_embeddings and \
            model.get_input_embeddings().weight.data_ptr() != \
            model.get_output_embeddings().weight.data_ptr():
        raise RuntimeError("Reference model did not tie input and output embeddings")

    max_absolute_error = 0.0
    absolute_error_sum = 0.0
    element_count = 0
    top1_matches = 0
    vector_count = 0
    greedy_prefix_matches = 0
    greedy_prefix_steps = 0
    quantized_nll = 0.0
    reference_nll = 0.0
    perplexity_token_count = 0
    with torch.inference_mode():
        for text in PROMPTS:
            token_ids = tokenizer.encode(text, add_special_tokens=True)
            if not token_ids:
                raise AssertionError(f"Reference tokenizer produced no tokens for {text!r}")
            native_prompt, native_decode, native_vocab = load_native(
                args.binary, args.weights, args.config, token_ids,
                quantized=args.native_q8,
            )
            if native_vocab != config.vocab_size:
                raise AssertionError("Native and reference vocab sizes differ")

            input_ids = torch.tensor([token_ids], dtype=torch.long)
            reference = model(input_ids=input_ids).logits[0].float()
            if len(native_prompt) != len(token_ids):
                raise AssertionError("Native prefill returned an incomplete prompt trace")
            for position, observed in enumerate(native_prompt):
                expected = reference[position].tolist()
                measured = metrics(expected, observed)
                differences = [abs(a - b) for a, b in zip(expected, observed)]
                max_absolute_error = max(max_absolute_error, max(differences))
                absolute_error_sum += sum(differences)
                element_count += len(differences)
                top1_matches += int(measured["top1"])
                vector_count += 1
                if not args.native_q8 and \
                        measured["max_abs"] > MAX_ABSOLUTE_TOLERANCE:
                    raise AssertionError(
                        f"Prefill logits differ at {text!r}, position {position}: "
                        f"{measured}"
                    )
                if args.native_q8 and position + 1 < len(token_ids):
                    target = token_ids[position + 1]
                    expected_max = max(expected)
                    observed_max = max(observed)
                    reference_nll += expected_max + math.log(sum(
                        math.exp(value - expected_max) for value in expected
                    )) - expected[target]
                    quantized_nll += observed_max + math.log(sum(
                        math.exp(value - observed_max) for value in observed
                    )) - observed[target]
                    perplexity_token_count += 1

            next_token = int(torch.argmax(reference[-1]).item())
            prefix = input_ids
            for step, (observed_token, observed_logits) in enumerate(native_decode):
                prefix = torch.cat(
                    (prefix, torch.tensor([[next_token]], dtype=torch.long)), dim=1
                )
                expected = model(input_ids=prefix).logits[0, -1].float().tolist()
                measured = metrics(expected, observed_logits)
                differences = [
                    abs(a - b) for a, b in zip(expected, observed_logits)
                ]
                max_absolute_error = max(max_absolute_error, max(differences))
                absolute_error_sum += sum(differences)
                element_count += len(differences)
                top1_matches += int(measured["top1"])
                vector_count += 1
                expected_token = int(torch.argmax(torch.tensor(expected)).item())
                if args.native_q8:
                    greedy_prefix_steps += 1
                    if observed_token != expected_token:
                        break
                    greedy_prefix_matches += 1
                elif measured["max_abs"] > MAX_ABSOLUTE_TOLERANCE or \
                        observed_token != expected_token:
                    raise AssertionError(
                        f"Cached decode differs at {text!r}, step {step}: "
                        f"logits={measured}, native_token={observed_token}, "
                        f"reference_token={expected_token}"
                    )
                else:
                    greedy_prefix_matches += 1
                    greedy_prefix_steps += 1
                next_token = expected_token

    if args.native_q8:
        if not perplexity_token_count:
            raise AssertionError("Not enough prompt tokens to evaluate Q8 perplexity")
        reference_perplexity = math.exp(reference_nll / perplexity_token_count)
        quantized_perplexity = math.exp(quantized_nll / perplexity_token_count)
        top1_agreement = top1_matches / max(1, vector_count)
        ppl_ratio = quantized_perplexity / reference_perplexity
        passed = top1_agreement >= 0.80 and ppl_ratio <= 1.10
        report = {
            "precision": "symmetric-row-wise-int8",
            "model": "HuggingFaceTB/SmolLM-135M",
            "revision": "1d461723eec654e65efdc40cf49301c89c0c92f4",
            "prompts": len(PROMPTS),
            "tokenizer_cases": len(TOKENIZER_CASES),
            "logit_vectors": vector_count,
            "max_absolute_error": max_absolute_error,
            "mean_absolute_error": absolute_error_sum / max(1, element_count),
            "top1_matches": top1_matches,
            "top1_agreement": top1_agreement,
            "greedy_prefix_matches": greedy_prefix_matches,
            "greedy_prefix_steps": greedy_prefix_steps,
            "reference_prompt_perplexity": reference_perplexity,
            "q8_prompt_perplexity": quantized_perplexity,
            "perplexity_ratio": ppl_ratio,
            "quality_gate": {
                "minimum_top1_agreement": 0.80,
                "maximum_perplexity_ratio": 1.10,
                "passed": passed,
            },
        }
        if args.report:
            with open(args.report, "w", encoding="utf-8") as output:
                json.dump(report, output, indent=2)
                output.write("\n")
        if not passed:
            raise AssertionError(
                "Q8 quality gate failed: "
                f"top1={top1_matches}/{vector_count}, "
                f"reference_ppl={reference_perplexity:.6g}, "
                f"q8_ppl={quantized_perplexity:.6g}"
            )
        print(
            f"SmolLM Q8 quality passed: prompts={len(PROMPTS)}, "
            f"tokenizer_cases={len(TOKENIZER_CASES)}, "
            f"logit_vectors={vector_count}, max_abs={max_absolute_error:.8g}, "
            f"mean_abs={absolute_error_sum / max(1, element_count):.8g}, "
            f"top1={top1_matches}/{vector_count}, "
            f"greedy_prefix={greedy_prefix_matches}/{greedy_prefix_steps}, "
            f"reference_ppl={reference_perplexity:.6g}, "
            f"q8_ppl={quantized_perplexity:.6g}"
        )
        return

    print(
        f"SmolLM parity passed: prompts={len(PROMPTS)}, "
        f"tokenizer_cases={len(TOKENIZER_CASES)}, "
        f"logit_vectors={vector_count}, max_abs={max_absolute_error:.8g}, "
        f"mean_abs={absolute_error_sum / element_count:.8g}, "
        f"top1={top1_matches}/{vector_count}"
    )


if __name__ == "__main__":
    main()
