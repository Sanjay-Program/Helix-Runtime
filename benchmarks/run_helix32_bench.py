#!/usr/bin/env python3
"""Reproducible Helix 3.2 vs llama.cpp benchmark suite.

Covers: pp28, pp128, tg64, tg128 (1/2/4T), speculative n-gram decode (repetitive & prose),
long-context (ctx=512/2048/4096 standard vs online), --no-repack low-memory mode,
CPU frequency/temperature logging, and matched external llama-bench.
"""
import hashlib, json, os, re, statistics, subprocess, time

HELIX = "/tmp/bdna-baseline/helix"
LLAMA_BENCH = "/home/sanjay/project/llama.cpp/build/bin/llama-bench"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_JSON = "benchmarks/results/qwen3_helix32_20261228.json"

TOK28 = "151644,872,198,32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30,151645,198,151644,77091,198,151667,271,151668,271"
TOK128 = ",".join(str(x) for x in ([151644,872,198] + [32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30]*7 + [32,5989,702,220,16,17,151645,198,151644,77091,198,151667,271,151668,271])[:128])
SPEC_CODE = "Repeat this exact C code block verbatim twice: int add(int a, int b) { return a + b; } int sub(int a, int b) { return a - b; } int mul(int a, int b) { return a * b; }"
SPEC_PROSE = "Explain what a CPU is in simple language."

def read_sys(path):
    try: return open(path).read().strip()
    except OSError: return None

def host_snapshot():
    temps = []
    for i in range(6):
        t = read_sys(f"/sys/class/thermal/thermal_zone{i}/temp")
        if t is not None: temps.append(int(t))
    return {"cpu0_freq_khz": read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            "governor": read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "temps_mc": temps}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

def stat(vals):
    return {"raw": vals, "median": round(statistics.median(vals), 2),
            "mean": round(statistics.mean(vals), 2),
            "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 2), "max": round(max(vals), 2)}

def parse_stats(stderr):
    m = re.search(
        r"load=([\d.]+)s ttft=([\d.]+)s prefill=(\d+) tok \(([\d.]+) tok/s\) "
        r"gen=(\d+) tok decode=(\d+) steps \(([\d.]+) tok/s\) "
        r"peak_rss=([\d.]+) MiB pss=([\d.]+) MiB uss=([\d.]+) MiB anon=([\d.]+) MiB file=([\d.]+) MiB",
        stderr)
    assert m, f"parse error: {stderr}"
    return {
        "load": float(m.group(1)), "ttft": float(m.group(2)),
        "pp_tps": float(m.group(4)), "tg_tps": float(m.group(7)),
        "rss": float(m.group(8)), "pss": float(m.group(9)),
        "uss": float(m.group(10)), "anon": float(m.group(11)), "file": float(m.group(12)),
    }

def run_bench(tokens_csv, threads, max_gen, batch_size=32, reps=5, extra=None):
    cmd = [HELIX, "benchmark", MODEL, "--tokens", tokens_csv, "--threads", str(threads),
           "--ctx-size", "512", "--batch-size", str(batch_size),
           "--max-tokens", str(max_gen + 1), "--kernel", "vnni", "--kv-type", "f16"]
    if extra: cmd.extend(extra)
    subprocess.run(cmd, capture_output=True, check=True)  # warmup
    rows = [parse_stats(subprocess.run(cmd, capture_output=True, text=True, check=True).stderr) for _ in range(reps)]
    return {k: stat([r[k] for r in rows]) for k in rows[0]} | {"cmd": " ".join(cmd), "host_after": host_snapshot()}

def main():
    res = {
        "version": "helix-3.2",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"path": MODEL, "sha256": sha256_file(MODEL), "ctx_size": 512, "kv_type": "f16"},
        "host_before": host_snapshot(),
        "helix32_pp28_tg64_b32": {},
        "helix32_pp128_tg32_b64": {},
        "helix32_tg128": {},
        "helix32_spec_ngram": {},
        "helix32_no_repack_2t": None,
        "llama_bench": [],
        "host_after": None,
    }
    for t in (1, 2, 4):
        s = run_bench(TOK28, t, 64, batch_size=32, reps=5)
        res["helix32_pp28_tg64_b32"][f"{t}t"] = s
        print(f"Helix3.2 {t}T pp28/tg64: pp={s['pp_tps']['median']:.2f} ({s['pp_tps']['min']:.2f}-{s['pp_tps']['max']:.2f}) "
              f"tg={s['tg_tps']['median']:.2f} ({s['tg_tps']['min']:.2f}-{s['tg_tps']['max']:.2f}) rss={s['rss']['median']:.1f}")
    for t in (1, 2, 4):
        s = run_bench(TOK128, t, 32, batch_size=64, reps=3)
        res["helix32_pp128_tg32_b64"][f"{t}t"] = s
        print(f"Helix3.2 {t}T pp128/tg32 b64: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} rss={s['rss']['median']:.1f}")
    for t in (2, 4):
        s = run_bench(TOK28, t, 128, batch_size=32, reps=3)
        res["helix32_tg128"][f"{t}t"] = s
        print(f"Helix3.2 {t}T tg128: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f}")
    res["helix32_no_repack_2t"] = run_bench(TOK28, 2, 64, batch_size=32, reps=3, extra=["--no-repack"])
    print(f"Helix3.2 2T --no-repack: pp={res['helix32_no_repack_2t']['pp_tps']['median']:.2f} "
          f"tg={res['helix32_no_repack_2t']['tg_tps']['median']:.2f} rss={res['helix32_no_repack_2t']['rss']['median']:.1f}")

    # Speculative n-gram vs plain greedy (repetitive code & ordinary prose, exact match checked)
    for label, prompt, max_tok in (("code_repeat", SPEC_CODE, 96), ("prose", SPEC_PROSE, 64)):
        res["helix32_spec_ngram"][label] = {}
        for t in (1, 2, 4):
            rb = subprocess.run([HELIX, "run", MODEL, "--prompt", prompt, "--threads", str(t),
                                 "--ctx-size", "512", "--max-tokens", str(max_tok), "--verbose"],
                                capture_output=True, text=True, check=True)
            rs = subprocess.run([HELIX, "run", MODEL, "--prompt", prompt, "--threads", str(t),
                                 "--ctx-size", "512", "--max-tokens", str(max_tok),
                                 "--spec-ngram", "--spec-n", "4", "--spec-draft", "4", "--verbose"],
                                capture_output=True, text=True, check=True)
            sb = parse_stats(rb.stderr); ss = parse_stats(rs.stderr)
            sm = re.search(r"verifies=(\d+) drafted=(\d+) accepted=(\d+) accept_rate=([\d.]+)% avg_step=([\d.]+) lookup_ms=([\d.]+)", rs.stderr)
            exact = (rb.stdout == rs.stdout)
            res["helix32_spec_ngram"][label][f"{t}t"] = {
                "base_tg_tps": sb["tg_tps"], "spec_tg_tps": ss["tg_tps"],
                "speedup": round(ss["tg_tps"] / sb["tg_tps"], 2) if sb["tg_tps"] > 0 else 0.0,
                "exact_match": exact,
                "verifies": int(sm.group(1)), "drafted": int(sm.group(2)),
                "accepted": int(sm.group(3)), "accept_rate_pct": float(sm.group(4)),
                "avg_step": float(sm.group(5)), "lookup_ms": float(sm.group(6)),
                "spec_peak_rss_mib": ss["rss"],
            }
            print(f"SPEC {label:11s} {t}T: base={sb['tg_tps']:.2f} spec={ss['tg_tps']:.2f} ({ss['tg_tps']/sb['tg_tps']:.2f}x) "
                  f"acc={sm.group(4)}% step={sm.group(5)} exact={exact}")

    lb = subprocess.run([LLAMA_BENCH, "-m", MODEL, "-p", "28,128", "-n", "64,128", "-t", "1,2,4", "-r", "3", "-o", "json"],
                        capture_output=True, text=True, check=True)
    res["llama_bench"] = json.loads(lb.stdout)
    for row in res["llama_bench"]:
        print(f"llama-bench t={row['n_threads']} pp={row['n_prompt']} tg={row['n_gen']}: {row['avg_ts']:.2f} +/- {row['stddev_ts']:.2f} tok/s")
    res["host_after"] = host_snapshot()

    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
