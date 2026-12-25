#!/usr/bin/env python3
"""Compare sequential F32 and row-wise Q8 SmolLM native runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import tempfile


BENCHMARK_LINE = re.compile(
    r"BDNA_BENCHMARK load_ms=([0-9.]+) prefill_tokens=(\d+) "
    r"prefill_ms=([0-9.]+) decode_steps=(\d+) decode_ms=([0-9.]+) "
    r"peak_rss_kib=(\d+)"
)
PROMPT_TOKEN_IDS = (19556, 28, 905, 17)
REVISION = "1d461723eec654e65efdc40cf49301c89c0c92f4"


def available_memory_kib():
    with open("/proc/meminfo", encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return None


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as checkpoint:
        while chunk := checkpoint.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def run_sample(binary, weights, config, precision):
    environment = os.environ.copy()
    environment.update(
        {
            "BDNA_BENCHMARK": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    before = available_memory_kib()
    with tempfile.TemporaryDirectory(prefix="bdna-smollm-bench-") as directory:
        output = os.path.join(directory, "logits.bin")
        command = [binary, weights, config, output]
        if precision == "q8":
            command.append("--q8")
        command.extend(str(token_id) for token_id in PROMPT_TOKEN_IDS)
        result = subprocess.run(
            command, check=False, capture_output=True, text=True,
            env=environment,
        )
    if result.returncode:
        raise RuntimeError(
            f"{precision} benchmark failed ({result.returncode}):\n"
            f"{result.stderr}\n{result.stdout}"
        )
    match = BENCHMARK_LINE.search(result.stderr)
    if not match:
        raise RuntimeError(
            f"{precision} benchmark did not report measurements:\n{result.stderr}"
        )
    load_ms, prefill_tokens, prefill_ms, decode_steps, decode_ms, peak_rss = \
        match.groups()
    return {
        "load_ms": float(load_ms),
        "prefill_tokens": int(prefill_tokens),
        "prefill_ms": float(prefill_ms),
        "decode_steps": int(decode_steps),
        "decode_ms": float(decode_ms),
        "peak_rss_kib": int(peak_rss),
        "mem_available_kib_before": before,
        "mem_available_kib_after": available_memory_kib(),
    }


def summarize(samples):
    fields = ("load_ms", "prefill_ms", "decode_ms", "peak_rss_kib")
    return {
        field: {
            "median": statistics.median(sample[field] for sample in samples),
            "min": min(sample[field] for sample in samples),
            "max": max(sample[field] for sample in samples),
        }
        for field in fields
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least one")

    samples = {"f32": [], "q8": []}
    warmups = {}
    for precision in ("f32", "q8"):
        warmups[precision] = run_sample(
            args.binary, args.weights, args.config, precision
        )
    for run in range(args.runs):
        order = ("f32", "q8") if run % 2 == 0 else ("q8", "f32")
        for precision in order:
            samples[precision].append(
                run_sample(args.binary, args.weights, args.config, precision)
            )

    result = {
        "metadata": {
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "host": platform.platform(),
            "cpu_count": os.cpu_count(),
            "model": "HuggingFaceTB/SmolLM-135M",
            "revision": REVISION,
            "weights_sha256": checkpoint_sha256(args.weights),
            "prompt_token_ids": PROMPT_TOKEN_IDS,
            "threads": 1,
            "method": (
                "One warm-up per precision, then sequential independent native "
                "processes in alternating F32/Q8 order; each process loads the "
                "checkpoint, prefills four prompt tokens, decodes four steps, "
                "and reports getrusage peak RSS."
            ),
        },
        "warmups": warmups,
        "samples": {
            precision: {
                "runs": values,
                "summary": summarize(values),
            }
            for precision, values in samples.items()
        },
    }
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
