#!/usr/bin/env python3
"""Run the configured BDNA TinyStories benchmark matrix and retain raw samples."""
import argparse
import json
import pathlib
import subprocess
import time


ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG = ROOT / "benchmarks/configs/competitive_cpu.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    prompts = config["prompt_matrix"]["byte_lengths"]
    generations = config["generation_matrix"]["decode_steps"]
    boundary_decode = config["prompt_matrix"]["context_boundary_decode_steps"]
    cases = [(length, config["prompt_matrix"]["decode_steps"]) for length in prompts]
    cases[-1] = (prompts[-1], boundary_decode)
    for count in generations:
        case = (prompts[0], count)
        if case not in cases:
            cases.append(case)

    results = []
    output = pathlib.Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    for prompt_bytes, decode_steps in cases:
        case_name = f"prompt{prompt_bytes}_decode{decode_steps}"
        raw_path = output.parent / f"{case_name}.json"
        command = [
            str(pathlib.Path(args.binary).resolve()),
            str(pathlib.Path(args.weights).resolve()),
            "x" * prompt_bytes,
            str(decode_steps),
            str(raw_path),
        ]
        started = time.time()
        completed = subprocess.run(
            command, check=False, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if completed.returncode:
            raise RuntimeError(
                f"{case_name} failed with status {completed.returncode}:\n"
                f"{completed.stdout}"
            )
        row = json.loads(raw_path.read_text())
        row.update({
            "case": case_name,
            "timestamp_epoch": started,
            "command": command,
            "stdout": completed.stdout,
        })
        results.append(row)
        lines = completed.stdout.splitlines()
        prefill = next(line for line in lines if line.startswith("prefill median="))
        decode = next(
            line for line in lines
            if line.startswith("single-token decode median=")
        )
        print(f"{case_name}: {prefill}; {decode}")

    output.write_text(json.dumps({
        "schema_version": 1,
        "configuration": str(CONFIG.relative_to(ROOT)),
        "model_sha256": config["model"]["sha256"],
        "results": results,
    }, indent=2) + "\n")
    print(f"Raw matrix written to {output}")


if __name__ == "__main__":
    main()
