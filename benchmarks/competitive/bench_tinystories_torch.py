#!/usr/bin/env python3
"""Benchmark the published TinyStories PyTorch model and an equivalent KV path."""
import argparse
import gc
import importlib.util
import json
import math
import os
import pathlib
import resource
import statistics
import sys
import time

PROCESS_START = time.perf_counter()
ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "benchmarks/configs/competitive_cpu.json"

try:
    import torch
    from safetensors.torch import load_file
except ImportError as error:
    raise SystemExit(f"PyTorch benchmark dependencies unavailable: {error}")


def load_reference(reference_dir, weights):
    source_path = pathlib.Path(reference_dir) / "gpt.py"
    spec = importlib.util.spec_from_file_location("tiny_stories_gpt", source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load reference model code: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.GPT(128, 5, 4)
    model.load_state_dict(load_file(weights, device="cpu"))
    model.eval()
    return model


def rotate(x, first_position):
    dimension = x.shape[-1]
    positions = torch.arange(first_position, first_position + x.shape[-2],
                             dtype=torch.float32)
    inverse = 1.0 / 10000 ** (
        torch.arange(0, dimension, 2, dtype=torch.float32) / dimension
    )
    angle = positions[:, None] * inverse[None, :]
    cosine = angle.cos().view(1, 1, x.shape[-2], dimension // 2)
    sine = angle.sin().view(1, 1, x.shape[-2], dimension // 2)
    first, second = x[..., 0::2], x[..., 1::2]
    return torch.stack((first * cosine - second * sine,
                        first * sine + second * cosine), dim=-1).flatten(-2)


class CachedReference:
    def __init__(self, model):
        self.model = model
        self.keys = None
        self.values = None
        self.length = 0

    def _block(self, block, hidden, position, previous_key=None,
               previous_value=None):
        batch, sequence, width = hidden.shape
        query, key, value = (
            block.qkv(block.ln1(hidden))
            .view(batch, sequence, 3, block.h, width // block.h)
            .permute(2, 0, 3, 1, 4)
        )
        query = rotate(query, position)
        key = rotate(key, position)
        if previous_key is not None:
            key = torch.cat((previous_key, key), dim=-2)
            value = torch.cat((previous_value, value), dim=-2)
        attended = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=previous_key is None
        ).transpose(1, 2).reshape(batch, sequence, width)
        hidden = hidden + block.o(attended)
        hidden = hidden + block.down(torch.nn.functional.gelu(
            block.up(block.ln2(hidden))
        ))
        return hidden, key, value

    def prefill(self, token_ids):
        hidden = self.model.emb(token_ids)
        keys, values = [], []
        for block in self.model.blocks:
            hidden, key, value = self._block(block, hidden, 0)
            keys.append(key)
            values.append(value)
        self.keys, self.values = keys, values
        self.length = token_ids.shape[1]
        return self.model.lnf(hidden)[:, -1, :] @ self.model.emb.weight.T

    def decode(self, token_id):
        token = torch.tensor([[token_id]], dtype=torch.long)
        hidden = self.model.emb(token)
        for index, block in enumerate(self.model.blocks):
            hidden, key, value = self._block(
                block, hidden, self.length, self.keys[index], self.values[index]
            )
            self.keys[index], self.values[index] = key, value
        self.length += 1
        return self.model.lnf(hidden)[:, -1, :] @ self.model.emb.weight.T


def summary(values):
    ordered = sorted(values)
    def percentile(p):
        return ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)]
    return {
        "count": len(values),
        "median_seconds": statistics.median(values),
        "mean_seconds": statistics.fmean(values),
        "stdev_seconds": statistics.pstdev(values),
        "p90_seconds": percentile(0.90),
        "p95_seconds": percentile(0.95),
        "p99_seconds": percentile(0.99),
        "raw_seconds": values,
    }


def current_rss_kib():
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def verify_cache(model, prompt_bytes, steps=4):
    tokens = torch.tensor([[120] * prompt_bytes], dtype=torch.long)
    session = CachedReference(model)
    cached_logits = session.prefill(tokens)
    reference_logits = model(tokens)[:, -1, :]
    if not torch.allclose(cached_logits, reference_logits, rtol=0.0, atol=1e-4):
        raise AssertionError(
            f"KV prefill mismatch at {prompt_bytes} bytes: "
            f"{(cached_logits - reference_logits).abs().max().item()}"
        )
    token = int(reference_logits.argmax(dim=-1).item())
    prefix = tokens
    for _ in range(steps):
        cached_logits = session.decode(token)
        prefix = torch.cat((prefix, torch.tensor([[token]], dtype=torch.long)), dim=1)
        reference_logits = model(prefix)[:, -1, :]
        if not torch.allclose(cached_logits, reference_logits, rtol=0.0, atol=1e-4):
            raise AssertionError(
                f"KV decode mismatch at prefix {prefix.shape[1]}: "
                f"{(cached_logits - reference_logits).abs().max().item()}"
            )
        token = int(reference_logits.argmax(dim=-1).item())


def benchmark_case(model, prompt_bytes, decode_tokens, warmups, repetitions):
    tokens = torch.tensor([[120] * prompt_bytes], dtype=torch.long)
    for _ in range(warmups):
        session = CachedReference(model)
        logits = session.prefill(tokens)
        token = int(logits.argmax(dim=-1).item())
        for _ in range(decode_tokens):
            logits = session.decode(token)
            token = int(logits.argmax(dim=-1).item())

    prefill_wall, prefill_cpu = [], []
    first_wall, first_cpu = [], []
    decode_wall, decode_cpu = [], []
    generation_wall, generation_cpu = [], []
    for _ in range(repetitions):
        session = CachedReference(model)
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        logits = session.prefill(tokens)
        prefill_wall.append(time.perf_counter() - wall_start)
        prefill_cpu.append(time.process_time() - cpu_start)

        session = CachedReference(model)
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        logits = session.prefill(tokens)
        token = int(logits.argmax(dim=-1).item())
        first_wall.append(time.perf_counter() - wall_start)
        first_cpu.append(time.process_time() - cpu_start)

        session = CachedReference(model)
        logits = session.prefill(tokens)
        token = int(logits.argmax(dim=-1).item())
        step_wall, step_cpu = [], []
        for _ in range(decode_tokens):
            cpu_start, wall_start = time.process_time(), time.perf_counter()
            logits = session.decode(token)
            token = int(logits.argmax(dim=-1).item())
            step_wall.append(time.perf_counter() - wall_start)
            step_cpu.append(time.process_time() - cpu_start)
        decode_wall.extend(step_wall)
        decode_cpu.extend(step_cpu)

        session = CachedReference(model)
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        logits = session.prefill(tokens)
        token = int(logits.argmax(dim=-1).item())
        for _ in range(decode_tokens):
            logits = session.decode(token)
            token = int(logits.argmax(dim=-1).item())
        generation_wall.append(time.perf_counter() - wall_start)
        generation_cpu.append(time.process_time() - cpu_start)

    return {
        "prompt_bytes": prompt_bytes,
        "prompt_tokens": prompt_bytes,
        "decode_steps": decode_tokens,
        "prefill": summary(prefill_wall),
        "prefill_cpu": summary(prefill_cpu),
        "first_token": summary(first_wall),
        "first_token_cpu": summary(first_cpu),
        "cached_decode_per_token": summary(decode_wall),
        "cached_decode_cpu_per_token": summary(decode_cpu),
        "end_to_end_generation": summary(generation_wall),
        "end_to_end_cpu": summary(generation_cpu),
        "prompt_tokens_per_second": prompt_bytes / statistics.median(prefill_wall),
        "decode_steps_per_second": 1.0 / statistics.median(decode_wall),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "steady_rss_kib": current_rss_kib(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--load-warmups", type=int, default=5)
    parser.add_argument("--load-repetitions", type=int, default=10)
    args = parser.parse_args()
    config = json.loads(pathlib.Path(args.config).read_text())
    if (args.warmups < 1 or args.repetitions < 2 or
            args.load_warmups < 1 or args.load_repetitions < 2):
        parser.error("Use at least one warm-up and two measured repetitions")

    torch.set_num_interop_threads(1)
    module_spec = importlib.util.spec_from_file_location(
        "tiny_stories_gpt", pathlib.Path(args.reference_dir) / "gpt.py"
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("Unable to load the pinned TinyStories reference")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    thread_counts = [int(value) for value in args.threads.split(",")]
    results = []
    load_measurements = []
    model = None

    for thread_count in thread_counts:
        torch.set_num_threads(thread_count)
        load_wall, load_cpu = [], []
        for _ in range(args.load_warmups):
            candidate = load_reference(args.reference_dir, args.weights)
            del candidate
            gc.collect()
        for _ in range(args.load_repetitions):
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            candidate = load_reference(args.reference_dir, args.weights)
            load_wall.append(time.perf_counter() - start_wall)
            load_cpu.append(time.process_time() - start_cpu)
            del candidate
            gc.collect()
        load_measurements.append({
            "threads": thread_count,
            "wall_seconds": load_wall,
            "cpu_seconds": load_cpu,
        })
        model = load_reference(args.reference_dir, args.weights)
        torch.set_num_threads(thread_count)
        with torch.inference_mode():
            prompt_lengths = config["prompt_matrix"]["byte_lengths"]
            steps_per_prompt = config["prompt_matrix"]["decode_steps"]
            cases = [
                (prompt, steps_per_prompt)
                for prompt in prompt_lengths[:-1]
            ]
            cases.append((
                prompt_lengths[-1],
                config["prompt_matrix"]["context_boundary_decode_steps"],
            ))
            for decode_steps in config["generation_matrix"]["decode_steps"]:
                case = (config["generation_matrix"]["prompt_bytes"], decode_steps)
                if case not in cases:
                    cases.append(case)
            for prompt_bytes, decode_tokens in cases:
                verify_cache(model, prompt_bytes)
                result = benchmark_case(
                    model, prompt_bytes, decode_tokens, args.warmups,
                    args.repetitions
                )
                result["threads"] = thread_count
                results.append(result)
                print(
                    f"threads={thread_count} prompt_bytes={prompt_bytes} "
                    f"decode={decode_tokens} "
                    f"prefill_tps={result['prompt_tokens_per_second']:.2f} "
                    f"decode_tps={result['decode_steps_per_second']:.2f} "
                    f"first_ms={result['first_token']['median_seconds']*1000:.3f} "
                    f"rss_kib={result['peak_rss_kib']}"
                )
        del model
        gc.collect()

    output = {
        "schema_version": 1,
        "engine": "PyTorch CPU, published TinyStories gpt.py with parity-tested benchmark KV-cache",
        "model": {
            "repository": "holland202/tiny-stories-1m",
            "revision": "c98f8cbf60000d9127ae351370ecabf0d9b0e0e2",
            "weights": os.path.realpath(args.weights),
        },
        "runtime": {
            "torch": torch.__version__,
            "threads": thread_counts,
            "interop_threads": torch.get_num_interop_threads(),
            "mkldnn": torch.backends.mkldnn.is_available(),
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "load_warmups": args.load_warmups,
            "load_repetitions": args.load_repetitions,
            "process_initialization_seconds": time.perf_counter() - PROCESS_START,
        },
        "configuration": str(pathlib.Path(args.config).resolve()),
        "model_load_samples": load_measurements,
        "results": results,
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    pathlib.Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(f"Raw PyTorch benchmark results written to {args.output}")


if __name__ == "__main__":
    main()
