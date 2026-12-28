#!/usr/bin/env python3
"""Reproducible Helix 3.1 vs llama.cpp benchmark suite.

Logs CPU frequency, governor, thermal zones, model SHA-256, raw repetitions,
medians, means, stddevs, min/max, and /proc/self/smaps_rollup memory metrics.
"""
import hashlib, json, os, re, statistics, subprocess, time

HELIX = "/tmp/bdna-baseline/helix"
LLAMA_BENCH = "/home/sanjay/project/llama.cpp/build/bin/llama-bench"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_JSON = "benchmarks/results/qwen3_helix31_20261228.json"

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
    return {
        "cpu0_freq_khz": read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
        "governor": read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "temps_mc": temps,
    }

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def stat(vals):
    return {
        "raw": vals,
        "median": round(statistics.median(vals), 2),
        "mean": round(statistics.mean(vals), 2),
        "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }

def run_helix(tokens_csv, threads, max_gen, batch_size=32, reps=5, extra=None):
    # Warm-up (1 unmeasured run for consistent cache/page state)
    cmd = [HELIX, "benchmark", MODEL, "--tokens", tokens_csv, "--threads", str(threads),
           "--ctx-size", "512", "--batch-size", str(batch_size),
           "--max-tokens", str(max_gen + 1), "--kernel", "vnni", "--kv-type", "f16"]
    if extra: cmd.extend(extra)
    subprocess.run(cmd, capture_output=True, check=True)

    pps, tgs, ttfts, loads, rsss, psss, usss, anons, files = [], [], [], [], [], [], [], [], []
    for _ in range(reps):
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m = re.search(
            r"load=([\d.]+)s ttft=([\d.]+)s prefill=(\d+) tok \(([\d.]+) tok/s\) "
            r"gen=(\d+) tok decode=(\d+) steps \(([\d.]+) tok/s\) "
            r"peak_rss=([\d.]+) MiB pss=([\d.]+) MiB uss=([\d.]+) MiB anon=([\d.]+) MiB file=([\d.]+) MiB",
            r.stderr)
        assert m, f"parse error: {r.stderr}"
        loads.append(float(m.group(1)))
        ttfts.append(float(m.group(2)))
        pps.append(float(m.group(4)))
        tgs.append(float(m.group(7)))
        rsss.append(float(m.group(8)))
        psss.append(float(m.group(9)))
        usss.append(float(m.group(10)))
        anons.append(float(m.group(11)))
        files.append(float(m.group(12)))
    return {
        "cmd": " ".join(cmd),
        "load_s": stat(loads), "ttft_s": stat(ttfts), "pp_tps": stat(pps), "tg_tps": stat(tgs),
        "peak_rss_mib": stat(rsss), "pss_mib": stat(psss), "uss_mib": stat(usss),
        "anon_mib": stat(anons), "file_mib": stat(files),
        "host_after": host_snapshot(),
    }

def main():
    res = {
        "version": "helix-3.1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"path": MODEL, "sha256": sha256_file(MODEL), "ctx_size": 512, "kv_type": "f16"},
        "host_before": host_snapshot(),
        "helix31_pp28_tg64_b32": {},
        "helix31_pp128_tg32_b64": {},
        "helix31_tg128_2t": None,
        "helix31_no_repack_2t": None,
        "llama_bench": [],
        "host_after": None,
    }
    for t in (1, 2, 4):
        s = run_helix(TOK28, t, 64, batch_size=32, reps=5)
        res["helix31_pp28_tg64_b32"][f"{t}t"] = s
        print(f"Helix3.1 {t}T pp28/tg64 b32: pp={s['pp_tps']['median']:.2f} ({s['pp_tps']['min']:.2f}-{s['pp_tps']['max']:.2f}) "
              f"tg={s['tg_tps']['median']:.2f} ({s['tg_tps']['min']:.2f}-{s['tg_tps']['max']:.2f}) "
              f"rss={s['peak_rss_mib']['median']:.1f} pss={s['pss_mib']['median']:.1f} load={s['load_s']['median']:.3f}s")
    for t in (1, 2, 4):
        s = run_helix(TOK128, t, 32, batch_size=64, reps=3)
        res["helix31_pp128_tg32_b64"][f"{t}t"] = s
        print(f"Helix3.1 {t}T pp128/tg32 b64: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} rss={s['peak_rss_mib']['median']:.1f}")
    s128 = run_helix(TOK28, 2, 128, batch_size=32, reps=3)
    res["helix31_tg128_2t"] = s128
    print(f"Helix3.1 2T tg128: pp={s128['pp_tps']['median']:.2f} tg={s128['tg_tps']['median']:.2f}")
    snr = run_helix(TOK28, 2, 64, batch_size=32, reps=3, extra=["--no-repack"])
    res["helix31_no_repack_2t"] = snr
    print(f"Helix3.1 2T --no-repack: pp={snr['pp_tps']['median']:.2f} tg={snr['tg_tps']['median']:.2f} rss={snr['peak_rss_mib']['median']:.1f}")

    lb = subprocess.run([LLAMA_BENCH, "-m", MODEL, "-p", "28,128", "-n", "64,128", "-t", "1,2,4", "-r", "3", "-o", "json"],
                        capture_output=True, text=True, check=True)
    res["llama_bench"] = json.loads(lb.stdout)
    for row in res["llama_bench"]:
        print(f"llama-bench t={row['n_threads']} pp={row['n_prompt']} tg={row['n_gen']}: {row['avg_ts']:.2f} +/- {row['stddev_ts']:.2f} tok/s")
    res["host_after"] = host_snapshot()

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
