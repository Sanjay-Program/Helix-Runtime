#!/usr/bin/env python3
"""Reproducible Helix 3.3 vs llama.cpp benchmark suite (same-session frequency capture).

Does NOT overwrite qwen3_helix32_20261228.json or earlier baseline JSONs.
Saves to benchmarks/results/qwen3_helix33_20261228.json.
"""
import hashlib, json, os, re, statistics, subprocess, time

HELIX = "/tmp/bdna-baseline/helix"
LLAMA_BENCH = "/home/sanjay/project/llama.cpp/build/bin/llama-bench"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_JSON = "benchmarks/results/qwen3_helix33_20261228.json"

TOK28 = "151644,872,198,32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30,151645,198,151644,77091,198,151667,271,151668,271"
TOK128 = ",".join(str(x) for x in ([151644,872,198] + [32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30]*7 + [32,5989,702,220,16,17,151645,198,151644,77091,198,151667,271,151668,271])[:128])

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
        "version": "helix-3.3",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"path": MODEL, "sha256": sha256_file(MODEL), "ctx_size": 512, "kv_type": "f16"},
        "reference_note": "llama.cpp 009a11332 (build 8737); second upstream clone skipped due to 4.5 GiB free disk (99% full /)",
        "host_before": host_snapshot(),
        "helix33_pp28_tg64_b32": {},
        "helix33_pp128_tg32_b64": {},
        "helix33_tg128": {},
        "helix33_no_repack_2t": None,
        "helix33_decode_profile_4t_tg128": None,
        "llama_bench": [],
        "host_after": None,
    }
    for t in (1, 2, 4):
        s = run_bench(TOK28, t, 64, batch_size=32, reps=5)
        res["helix33_pp28_tg64_b32"][f"{t}t"] = s
        print(f"Helix3.3 {t}T pp28/tg64: pp={s['pp_tps']['median']:.2f} ({s['pp_tps']['min']:.2f}-{s['pp_tps']['max']:.2f}) "
              f"tg={s['tg_tps']['median']:.2f} ({s['tg_tps']['min']:.2f}-{s['tg_tps']['max']:.2f}) "
              f"rss={s['rss']['median']:.1f} freq={s['host_after']['cpu0_freq_khz']}")
    for t in (1, 2, 4):
        s = run_bench(TOK128, t, 32, batch_size=64, reps=3)
        res["helix33_pp128_tg32_b64"][f"{t}t"] = s
        print(f"Helix3.3 {t}T pp128/tg32 b64: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} "
              f"rss={s['rss']['median']:.1f} freq={s['host_after']['cpu0_freq_khz']}")
    for t in (2, 4):
        s = run_bench(TOK28, t, 128, batch_size=32, reps=3)
        res["helix33_tg128"][f"{t}t"] = s
        print(f"Helix3.3 {t}T tg128: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} freq={s['host_after']['cpu0_freq_khz']}")
    res["helix33_no_repack_2t"] = run_bench(TOK28, 2, 64, batch_size=32, reps=3, extra=["--no-repack"])
    print(f"Helix3.3 2T --no-repack: pp={res['helix33_no_repack_2t']['pp_tps']['median']:.2f} "
          f"tg={res['helix33_no_repack_2t']['tg_tps']['median']:.2f} rss={res['helix33_no_repack_2t']['rss']['median']:.1f}")

    # Decode phase profile (HELIX_PROFILE=1) at 4T tg128
    env = os.environ.copy(); env["HELIX_PROFILE"] = "1"
    pr = subprocess.run([HELIX, "benchmark", MODEL, "--tokens", TOK28, "--threads", "4",
                         "--ctx-size", "512", "--batch-size", "32", "--max-tokens", "129",
                         "--kernel", "vnni", "--kv-type", "f16"],
                        capture_output=True, text=True, check=True, env=env)
    res["helix33_decode_profile_4t_tg128"] = pr.stderr.strip()
    print(f"HELIX_PROFILE 4T tg128:\n{pr.stderr.strip()}")

    # Same-session external llama-bench
    for t in (1, 2, 4):
        cmd = [LLAMA_BENCH, "-m", MODEL, "-t", str(t), "-p", "28,128", "-n", "64,128",
               "-ctk", "f16", "-ctv", "f16", "-r", "3", "-o", "json"]
        lr = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parsed = json.loads(lr.stdout)
        res["llama_bench"].append({"threads": t, "cmd": " ".join(cmd), "results": parsed, "host_after": host_snapshot()})
        for row in parsed:
            print(f"llama-bench {t}T p={row['n_prompt']} n={row['n_gen']}: "
                  f"{row['avg_ts']:.2f} ± {row['stddev_ts']:.2f} tok/s")

    res["host_after"] = host_snapshot()
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
