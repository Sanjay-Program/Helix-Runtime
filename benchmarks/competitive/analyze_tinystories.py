#!/usr/bin/env python3
"""Aggregate the raw TinyStories BDNA and PyTorch benchmark samples."""
import json
import math
import pathlib
import statistics


ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/competitive_20261201"


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize(values):
    return {
        "samples": len(values),
        "median_seconds": statistics.median(values),
        "mean_seconds": statistics.fmean(values),
        "population_stdev_seconds": statistics.pstdev(values),
        "p90_seconds": percentile(values, 0.90),
        "p95_seconds": percentile(values, 0.95),
        "p99_seconds": percentile(values, 0.99),
    }


def main():
    native = json.loads((RESULTS / "native_tinystories_raw.json").read_text())
    torch = json.loads(
        (RESULTS / "pytorch_tinystories_thread1_matched_raw.json").read_text()
    )
    scaling_torch = json.loads(
        (RESULTS / "pytorch_tinystories_raw.json").read_text()
    )
    native_cases = {
        (row["prompt_bytes"], row.get("decode_steps", row.get("generated_tokens"))): row
        for row in native["results"]
    }
    torch_cases = {
        (row["prompt_bytes"], row.get("decode_steps", row.get("decode_tokens"))): row
        for row in torch["results"]
    }

    comparisons = []
    for (prompt, generated), native_row in sorted(native_cases.items()):
        torch_row = torch_cases[(prompt, generated)]
        native_prefill = summarize(native_row["prefill_seconds"])
        torch_prefill = summarize(torch_row["prefill"]["raw_seconds"])
        native_decode = summarize(native_row["decode_token_seconds"])
        torch_decode = summarize(torch_row["cached_decode_per_token"]["raw_seconds"])
        native_decode_cpu = summarize(native_row["decode_token_cpu_seconds"])
        torch_decode_cpu = summarize(
            torch_row["cached_decode_cpu_per_token"]["raw_seconds"]
        )
        native_first = summarize(native_row["first_token_seconds"])
        torch_first = summarize(torch_row["first_token"]["raw_seconds"])
        native_end_to_end = summarize(
            native_row["end_to_end_generation_seconds"]
        )
        torch_end_to_end = summarize(
            torch_row["end_to_end_generation"]["raw_seconds"]
        )
        native_tps = 1.0 / native_decode["median_seconds"]
        torch_tps = 1.0 / torch_decode["median_seconds"]
        native_cpu_efficiency = 1.0 / native_decode_cpu["mean_seconds"]
        torch_cpu_efficiency = 1.0 / torch_decode_cpu["mean_seconds"]
        native_rss = native_row["process_peak_rss_kib"] * 1024
        torch_rss = torch_row["peak_rss_kib"] * 1024
        comparisons.append({
            "prompt_bytes": prompt,
            "prompt_tokens": prompt,
            "decode_steps": generated,
            "bdna": {
                "model_load": summarize(native_row["model_load_seconds"]),
                "prefill": native_prefill,
                "prefill_tokens_per_second": prompt / native_prefill["median_seconds"],
                "first_token": native_first,
                "end_to_end_generation": native_end_to_end,
                "decode_per_token": native_decode,
                "decode_steps_per_second": native_tps,
                "decode_cpu_per_token": native_decode_cpu,
                "decode_steps_per_cpu_core_second": native_cpu_efficiency,
                "decode_cpu_utilization_percent": (
                    100.0 * native_decode_cpu["mean_seconds"]
                    / native_decode["mean_seconds"]
                ),
                "peak_process_rss_bytes": native_rss,
            },
            "pytorch_one_thread": {
                "prefill": torch_prefill,
                "prefill_tokens_per_second": prompt / torch_prefill["median_seconds"],
                "first_token": torch_first,
                "end_to_end_generation": torch_end_to_end,
                "decode_per_token": torch_decode,
                "decode_steps_per_second": torch_tps,
                "decode_cpu_per_token": torch_decode_cpu,
                "decode_steps_per_cpu_core_second": torch_cpu_efficiency,
                "decode_cpu_utilization_percent": (
                    100.0 * torch_decode_cpu["mean_seconds"]
                    / torch_decode["mean_seconds"]
                ),
                "peak_process_rss_bytes": torch_rss,
            },
            "ratios": {
                "bdna_over_pytorch_prefill_speed": (
                    prompt / native_prefill["median_seconds"]
                    / (prompt / torch_prefill["median_seconds"])
                ),
                "bdna_over_pytorch_decode_speed": native_tps / torch_tps,
                "bdna_over_pytorch_cpu_efficiency": (
                    native_cpu_efficiency / torch_cpu_efficiency
                ),
                "bdna_first_token_latency_improvement_percent": (
                    100.0 * (torch_first["median_seconds"] - native_first["median_seconds"])
                    / torch_first["median_seconds"]
                ),
                "bdna_end_to_end_latency_improvement_percent": (
                    100.0 * (
                        torch_end_to_end["median_seconds"]
                        - native_end_to_end["median_seconds"]
                    ) / torch_end_to_end["median_seconds"]
                ),
                "bdna_peak_process_rss_reduction_percent": (
                    100.0 * (torch_rss - native_rss) / torch_rss
                ),
            },
        })

    scaling = []
    for row in scaling_torch["results"]:
        scaling.append({
            "threads": row["threads"],
            "prompt_bytes": row["prompt_bytes"],
            "decode_steps": row.get("decode_steps", row.get("decode_tokens")),
            "prefill": summarize(row["prefill"]["raw_seconds"]),
            "prefill_tokens_per_second": row["prompt_tokens_per_second"],
            "first_token": summarize(row["first_token"]["raw_seconds"]),
            "decode_per_token": summarize(row["cached_decode_per_token"]["raw_seconds"]),
            "decode_steps_per_second": row.get(
                "decode_steps_per_second", row.get("decode_tokens_per_second")
            ),
            "decode_cpu_per_token": summarize(
                row["cached_decode_cpu_per_token"]["raw_seconds"]
            ),
            "peak_process_rss_kib": row["peak_rss_kib"],
        })

    torch_one_thread_load = next(
        row for row in torch["model_load_samples"] if row["threads"] == 1
    )
    summary = {
        "schema_version": 1,
        "model_sha256": native["model_sha256"],
        "comparison_scope": (
            "Same TinyStories F32 checkpoint; BDNA native C versus PyTorch "
            "published reference with parity-tested KV-cache execution."
        ),
        "metric_definitions": {
            "prefill_tokens_per_second": "input byte-token count / prefill wall seconds",
            "decode_steps_per_second": "1 / median isolated decode-step wall seconds",
            "cpu_core_efficiency": "generated tokens / process CPU core-seconds",
            "cpu_utilization_percent": "process CPU time / wall time * 100",
            "memory": "whole-process peak RSS; includes runtime overhead",
            "percentiles": (
                "nearest-rank empirical percentiles; p90/p95/p99 are descriptive "
                "and have limited resolution for ten-run wall samples"
            ),
        },
        "model_loading": {
            "bdna_all_prompt_cases": summarize([
                value
                for row in native["results"]
                for value in row["model_load_seconds"]
            ]),
            "pytorch_one_thread": summarize(torch_one_thread_load["wall_seconds"]),
            "pytorch_other_thread_settings": {
                str(row["threads"]): summarize(row["wall_seconds"])
                for row in torch["model_load_samples"]
            },
        },
        "paired_cases": comparisons,
        "pytorch_thread_scaling": scaling,
        "pytorch_thread_scaling_campaign": (
            "The original 1/2/4/8-thread matrix; see raw file "
            "pytorch_tinystories_raw.json. Pairwise comparison rows use the "
            "separate one-thread rerun."
        ),
        "limits": [
            "No operator-level profile was collected; do not infer per-operator percentages.",
            "BDNA is single-threaded; thread scaling is available only for PyTorch.",
            "Process RSS is not a model-only allocation measurement.",
            "Host load, powersave governor, and swap use limit generalization.",
        ],
    }
    output = RESULTS / "tinystories_aggregate.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
