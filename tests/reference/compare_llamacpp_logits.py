#!/usr/bin/env python3
"""Direct logit-level comparison between Helix (standalone) and llama.cpp (external libllama.so).

Usage:
  python3 tests/reference/compare_llamacpp_logits.py
"""
import json, math, os, struct, subprocess, sys

HELIX = "/tmp/bdna-baseline/helix"
LLAMA_DUMP = "/tmp/llama_dump_logits"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_JSON = "benchmarks/results/logit_parity_helix31.json"

PROMPTS = {
    "apples_28": [151644,872,198,32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30,151645,198,151644,77091,198,151667,271,151668,271],
    "cpu_short": [151644,872,198,74763,1128,264,13275,374,304,4285,4128,13,151645,198,151644,77091,198,151667,271,151668,271],
    "repeat_128": ([151644,872,198] + [32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30]*7 + [32,5989,702,220,16,17,151645,198,151644,77091,198,151667,271,151668,271])[:128],
}

def read_f32(path):
    raw = open(path, "rb").read()
    n = len(raw) // 4
    return struct.unpack(f"<{n}f", raw)

def compare(ref, got):
    assert len(ref) == len(got), f"len mismatch {len(ref)} vs {len(got)}"
    n = len(ref)
    max_abs = 0.0
    sum_abs = 0.0
    dot = 0.0
    nr = 0.0
    ng = 0.0
    sum_rel = 0.0
    for a, b in zip(ref, got):
        d = abs(a - b)
        if d > max_abs: max_abs = d
        sum_abs += d
        sum_rel += d / max(abs(a), 1e-6)
        dot += a * b
        nr += a * a
        ng += b * b
    cos = dot / (math.sqrt(nr) * math.sqrt(ng)) if nr > 0 and ng > 0 else 0.0
    top5_ref = sorted(range(n), key=lambda i: ref[i], reverse=True)[:5]
    top5_got = sorted(range(n), key=lambda i: got[i], reverse=True)[:5]
    top5_overlap = len(set(top5_ref) & set(top5_got))
    return {
        "n_logits": n,
        "cosine": round(cos, 10),
        "max_abs_err": round(max_abs, 6),
        "mean_abs_err": round(sum_abs / n, 6),
        "mean_rel_err": round(sum_rel / n, 6),
        "top1_ref": top5_ref[0],
        "top1_got": top5_got[0],
        "top1_match": top5_ref[0] == top5_got[0],
        "top5_ref": top5_ref,
        "top5_got": top5_got,
        "top5_overlap": top5_overlap,
    }

def main():
    results = {"model": MODEL, "comparisons": {}}
    configs = [
        ("p16_f16kv_b32", ["--kernel", "vnni", "--kv-type", "f16", "--batch-size", "32"]),
        ("p16_f32kv_b32", ["--kernel", "vnni", "--kv-type", "f32", "--batch-size", "32"]),
        ("norepack_f16kv", ["--kernel", "vnni", "--kv-type", "f16", "--no-repack", "--batch-size", "32"]),
        ("avx2_f32_f32kv", ["--kernel", "avx2-f32", "--kv-type", "f32", "--no-repack", "--batch-size", "32"]),
    ]

    for pname, toks in PROMPTS.items():
        csv = ",".join(str(x) for x in toks)
        ref_bin = f"/tmp/ll_{pname}.bin"
        r = subprocess.run([LLAMA_DUMP, MODEL, csv, ref_bin, "2", "8" if pname == "apples_28" else "0"],
                           capture_output=True, text=True, check=True)
        ref = read_f32(ref_bin)
        ll_greedy = None
        for line in r.stdout.splitlines():
            if line.startswith("GREEDY:"):
                ll_greedy = [int(x) for x in line.split(":", 1)[1].split(",") if x.strip()]
        results["comparisons"][pname] = {"llama_greedy_8": ll_greedy, "modes": {}}

        for cname, flags in configs:
            if cname == "avx2_f32_f32kv" and pname == "repeat_128":
                continue  # keep fast
            got_bin = f"/tmp/hx_{pname}_{cname}.bin"
            cmd = [HELIX, "benchmark", MODEL, "--tokens", csv, "--threads", "2",
                   "--ctx-size", "512", "--max-tokens", "1", "--logits-out", got_bin] + flags
            subprocess.run(cmd, capture_output=True, check=True)
            got = read_f32(got_bin)
            m = compare(ref, got)
            results["comparisons"][pname]["modes"][cname] = m
            print(f"{pname:12s} {cname:16s} | cos={m['cosine']:.8f} max={m['max_abs_err']:.4f} "
                  f"mae={m['mean_abs_err']:.4f} top1={m['top1_got']}/{m['top1_ref']}({m['top1_match']}) top5={m['top5_overlap']}/5")
            if os.path.exists(got_bin): os.remove(got_bin)
        if os.path.exists(ref_bin): os.remove(ref_bin)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
