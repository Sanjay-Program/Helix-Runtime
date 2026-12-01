#!/usr/bin/env python3
"""Render reproducible SVG charts from the TinyStories aggregate JSON."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/competitive_20261201"
OUTPUT = ROOT / "docs/benchmarks/assets"
HOST_LABEL = "Intel Core i3-1125G4, Linux x86_64"


def save_svg(figure, filename):
    path = OUTPUT / filename
    figure.savefig(path, format="svg")
    normalized = "\n".join(
        line.rstrip() for line in path.read_text().splitlines()
    ) + "\n"
    path.write_text(normalized)


def save_grouped_chart(rows, bdna_key, torch_key, title, ylabel, filename):
    prompts = [row["prompt_bytes"] for row in rows]
    x = np.arange(len(prompts))
    width = 0.36
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")

    def value(row, engine, key):
        result = row[engine][key]
        if key in ("first_token", "end_to_end_generation"):
            return result["median_seconds"] * 1000
        return result

    bdna = [value(row, "bdna", bdna_key) for row in rows]
    torch = [value(row, "pytorch_one_thread", torch_key) for row in rows]
    axis.bar(x - width / 2, bdna, width, label="BDNA native C, 1 thread", color="#2367a8")
    axis.bar(x + width / 2, torch, width, label="PyTorch, 1 thread", color="#e78b32")
    axis.set_xticks(x, [f"{prompt} bytes" for prompt in prompts])
    axis.set_ylabel(ylabel)
    axis.set_title(f"{title}\n{HOST_LABEL}")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_svg(fig, filename)
    plt.close(fig)


def main():
    aggregate = json.loads((RESULTS / "tinystories_aggregate.json").read_text())
    rows = [row for row in aggregate["paired_cases"] if row["decode_steps"] == 32]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    save_grouped_chart(
        rows,
        "prefill_tokens_per_second",
        "prefill_tokens_per_second",
        "TinyStories F32 prefill throughput (32-token generation case)",
        "Input byte-tokens / second",
        "tinystories_prefill.svg",
    )
    save_grouped_chart(
        rows,
        "decode_steps_per_second",
        "decode_steps_per_second",
        "TinyStories F32 cached decode throughput",
        "Generated tokens / second",
        "tinystories_decode.svg",
    )
    save_grouped_chart(
        rows,
        "first_token",
        "first_token",
        "TinyStories F32 prompt-to-first-token latency",
        "Milliseconds (median)",
        "tinystories_first_token.svg",
    )
    save_grouped_chart(
        rows,
        "end_to_end_generation",
        "end_to_end_generation",
        "TinyStories F32 prefill plus fixed decode-call latency",
        "Milliseconds (median)",
        "tinystories_end_to_end.svg",
    )
    save_grouped_chart(
        rows,
        "decode_cpu_utilization_percent",
        "decode_cpu_utilization_percent",
        "TinyStories F32 decode CPU utilization",
        "Process CPU time / wall time (%)",
        "tinystories_cpu_utilization.svg",
    )

    memory = next(
        row for row in aggregate["paired_cases"]
        if row["prompt_bytes"] == 16 and row["decode_steps"] == 32
    )
    fig, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    labels = ["BDNA native C", "PyTorch process"]
    values = [
        memory["bdna"]["peak_process_rss_bytes"] / (1024 * 1024),
        memory["pytorch_one_thread"]["peak_process_rss_bytes"] / (1024 * 1024),
    ]
    axis.bar(labels, values, color=["#2367a8", "#e78b32"])
    axis.set_ylabel("Peak process RSS (MiB)")
    axis.set_title(
        f"TinyStories F32 process memory (16-byte prompt case)\n{HOST_LABEL}"
    )
    axis.grid(axis="y", alpha=0.25)
    save_svg(fig, "tinystories_peak_rss.svg")
    plt.close(fig)

    scaling = [
        row for row in aggregate["pytorch_thread_scaling"]
        if row["prompt_bytes"] == 128 and row["decode_steps"] == 32
    ]
    scaling.sort(key=lambda row: row["threads"])
    threads = [row["threads"] for row in scaling]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
    axes[0].plot(
        threads, [row["prefill_tokens_per_second"] for row in scaling],
        marker="o", color="#2367a8",
    )
    axes[0].set_title("Prefill")
    axes[0].set_ylabel("Input byte-tokens / second")
    axes[1].plot(
        threads, [row["decode_steps_per_second"] for row in scaling],
        marker="o", color="#e78b32",
    )
    axes[1].set_title("Cached decode")
    axes[1].set_ylabel("Generated tokens / second")
    for axis in axes:
        axis.set_xlabel("PyTorch intra-op threads")
        axis.set_xticks(threads)
        axis.grid(alpha=0.25)
    fig.suptitle(
        f"PyTorch thread scaling, TinyStories F32 (128-byte prompt)\n{HOST_LABEL}"
    )
    save_svg(fig, "tinystories_thread_scaling.svg")
    plt.close(fig)
    print(f"Wrote SVG charts to {OUTPUT}")


if __name__ == "__main__":
    main()
