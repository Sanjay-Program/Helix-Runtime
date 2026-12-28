#!/usr/bin/env python3
"""Helix 3.4 reproducible benchmark, dynamic-KV, adaptive-spec, and llama.cpp comparison suite."""
import hashlib, json, os, re, statistics, subprocess, time

HELIX = "/tmp/bdna-baseline/helix"
LLAMA_BENCH = "/home/sanjay/project/llama.cpp/build/bin/llama-bench"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_JSON = "benchmarks/results/helix34_results.json"

TOK32 = ",".join(str(x) for x in ([151644,872,198,32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30,151645,198,151644,77091,198,151667,271,151668,271,785,6722,315,9625])[:32])
TOK128 = ",".join(str(x) for x in ([151644,872,198] + [32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30]*7 + [32,5989,702,220,16,17,151645,198,151644,77091,198,151667,271,151668,271])[:128])
TOK512 = ",".join(str(x) for x in ([151644,872,198] + [(i * 4219 + 19) % 15000 + 50 for i in range(509)]))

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

def run_bench(tokens_csv, threads, max_gen, batch_size=32, ctx=512, reps=5, extra=None):
    cmd = [HELIX, "--benchmark", MODEL, "--tokens", tokens_csv, "--threads", str(threads),
           "--ctx-size", str(ctx), "--batch-size", str(batch_size),
           "--max-tokens", str(max_gen + 1), "--kernel", "vnni", "--kv-type", "f16"]
    if extra: cmd.extend(extra)
    subprocess.run(cmd, capture_output=True, check=True)  # warmup
    rows = [parse_stats(subprocess.run(cmd, capture_output=True, text=True, check=True).stderr) for _ in range(reps)]
    return {k: stat([r[k] for r in rows]) for k in rows[0]} | {"cmd": " ".join(cmd), "host_after": host_snapshot()}

def run_spec_suite():
    workloads = {
        "source_code": (
            "def add_vec(a, b):\n    out = []\n    for i in range(len(a)):\n        out.append(a[i] + b[i])\n    return out\n\n"
            "def sub_vec(a, b):\n    out = []\n    for i in range(len(a)):\n        out.append(a[i] - b[i])\n    return out\n\n"
            "def mul_vec(a, b):\n"
        ),
        "repetitive": (
            "ITEM-001: status=OK count=10 mode=fast\n"
            "ITEM-002: status=OK count=20 mode=fast\n"
            "ITEM-003: status=OK count=30 mode=fast\n"
            "ITEM-004: status=OK count=40 mode=fast\n"
            "ITEM-005: "
        ),
        "natural_prose": (
            "Explain briefly how CPU caches improve neural network matrix multiplication latency on laptops without a dedicated GPU."
        ),
        "structured_json": (
            '[{"id": 1, "name": "alpha", "enabled": true, "role": "worker"},\n'
            ' {"id": 2, "name": "beta", "enabled": true, "role": "worker"},\n'
            ' {"id": 3, "name": "gamma", "enabled": true, "role": "worker"},\n'
            ' {"id": 4, "name": "'
        ),
        "random_tokens": "zxq7 plm2 kvr9 bnt4 hwd6 qyf8 mcz1 jgs5 vkp3 rlx0 tnw9 dbe2 fha7 uyo4",
        "repeated_chat": (
            "<|im_start|>user\nAnswer in one short line: What is 2+2?<|im_end|>\n"
            "<|im_start|>assistant\n2+2 is 4.<|im_end|>\n"
            "<|im_start|>user\nAnswer in one short line: What is 3+3?<|im_end|>\n"
            "<|im_start|>assistant\n3+3 is 6.<|im_end|>\n"
            "<|im_start|>user\nAnswer in one short line: What is 4+4?<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
    }
    rows = []
    for name, prompt in workloads.items():
        def go(extra):
            cmd = [HELIX, "run", MODEL, "--prompt", prompt, "--raw-prompt",
                   "--threads", "4", "--ctx-size", "1024", "--batch-size", "64",
                   "--max-tokens", "96", "--temperature", "0", "--kernel", "vnni",
                   "--kv-type", "f16", "--attn", "online", "--verbose"] + extra
            r = subprocess.run(cmd, capture_output=True, text=True, check=True)
            out = r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout
            return out, parse_stats(r.stderr), r.stderr
        bo, bs, _ = go([])
        ao, as_, ae = go(["--spec-ngram", "--spec-adaptive"])
        fo, fs, _ = go(["--spec-ngram", "--spec-fixed"])
        assert ao == bo and fo == bo, f"Spec divergence on {name}!"
        sm = re.search(r"verifies=(\d+) drafted=(\d+) accepted=(\d+) accept_rate=([\d.]+)% avg_step=([\d.]+) backoffs=(\d+) lookup_ms=([\d.]+)", ae)
        row = {
            "workload": name, "ordinary_tps": bs["tg_tps"],
            "adaptive_tps": as_["tg_tps"], "adaptive_speedup": round(as_["tg_tps"]/bs["tg_tps"], 2),
            "fixed_tps": fs["tg_tps"], "fixed_speedup": round(fs["tg_tps"]/bs["tg_tps"], 2),
            "exact_adaptive": ao == bo, "exact_fixed": fo == bo,
            "verifies": int(sm.group(1)), "drafted": int(sm.group(2)), "accepted": int(sm.group(3)),
            "accept_rate_pct": float(sm.group(4)), "avg_step": float(sm.group(5)),
            "backoffs": int(sm.group(6)), "lookup_ms": float(sm.group(7)),
        }
        rows.append(row)
        print(f"  spec {name:16s} base={row['ordinary_tps']:5.2f} adp={row['adaptive_tps']:5.2f} ({row['adaptive_speedup']:.2f}x) "
              f"fix={row['fixed_tps']:5.2f} ({row['fixed_speedup']:.2f}x) acc={row['accept_rate_pct']}% bo={row['backoffs']} exact=True")
    return rows

def main():
    res = {
        "version": "helix-3.4",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"path": MODEL, "sha256": sha256_file(MODEL), "kv_type": "f16"},
        "host_before": host_snapshot(),
        "pp32_tg64_b32": {},
        "pp128_tg32_b64": {},
        "pp512_online_4t": None,
        "tg128": {},
        "no_repack_2t": None,
        "dynamic_kv_ctx2048_short": None,
        "decode_profile_4t_tg128": None,
        "spec_adaptive": [],
        "llama_bench": [],
        "host_after": None,
    }
    for t in (1, 2, 4):
        s = run_bench(TOK32, t, 64, batch_size=32, ctx=512, reps=5)
        res["pp32_tg64_b32"][f"{t}t"] = s
        print(f"Helix3.4 {t}T pp32/tg64: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} ({s['tg_tps']['min']:.2f}-{s['tg_tps']['max']:.2f}) rss={s['rss']['median']:.1f} freq={s['host_after']['cpu0_freq_khz']}")
    for t in (1, 2, 4):
        s = run_bench(TOK128, t, 32, batch_size=64, ctx=512, reps=3)
        res["pp128_tg32_b64"][f"{t}t"] = s
        print(f"Helix3.4 {t}T pp128/tg32: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} rss={s['rss']['median']:.1f} freq={s['host_after']['cpu0_freq_khz']}")
    res["pp512_online_4t"] = run_bench(TOK512, 4, 16, batch_size=64, ctx=1024, reps=3, extra=["--attn", "online"])
    print(f"Helix3.4 4T pp512 online: pp={res['pp512_online_4t']['pp_tps']['median']:.2f} tg={res['pp512_online_4t']['tg_tps']['median']:.2f} rss={res['pp512_online_4t']['rss']['median']:.1f}")
    for t in (2, 4):
        s = run_bench(TOK32, t, 128, batch_size=32, ctx=512, reps=3)
        res["tg128"][f"{t}t"] = s
        print(f"Helix3.4 {t}T tg128: pp={s['pp_tps']['median']:.2f} tg={s['tg_tps']['median']:.2f} freq={s['host_after']['cpu0_freq_khz']}")
    res["no_repack_2t"] = run_bench(TOK32, 2, 64, batch_size=32, ctx=512, reps=3, extra=["--no-repack"])
    print(f"Helix3.4 2T --no-repack: pp={res['no_repack_2t']['pp_tps']['median']:.2f} tg={res['no_repack_2t']['tg_tps']['median']:.2f} rss={res['no_repack_2t']['rss']['median']:.1f}")
    res["dynamic_kv_ctx2048_short"] = run_bench(TOK32, 4, 32, batch_size=32, ctx=2048, reps=3, extra=["--attn", "online"])
    print(f"Helix3.4 4T ctx=2048 short (dynamic KV): rss={res['dynamic_kv_ctx2048_short']['rss']['median']:.1f} pss={res['dynamic_kv_ctx2048_short']['pss']['median']:.1f} anon={res['dynamic_kv_ctx2048_short']['anon']['median']:.1f}")

    env = os.environ.copy(); env["HELIX_PROFILE"] = "1"
    pr = subprocess.run([HELIX, "--benchmark", MODEL, "--tokens", TOK32, "--threads", "4",
                         "--ctx-size", "512", "--batch-size", "32", "--max-tokens", "129",
                         "--kernel", "vnni", "--kv-type", "f16"],
                        capture_output=True, text=True, check=True, env=env)
    res["decode_profile_4t_tg128"] = pr.stderr.strip()
    print(f"HELIX_PROFILE 4T tg128:\n{pr.stderr.strip()}")

    print("=== Speculative Adaptive (6 workloads, 4T, exponential backoff) ===")
    res["spec_adaptive"] = run_spec_suite()

    for t in (1, 2, 4):
        cmd = [LLAMA_BENCH, "-m", MODEL, "-t", str(t), "-p", "32,128", "-n", "64,128",
               "-ctk", "f16", "-ctv", "f16", "-r", "3", "-o", "json"]
        lr = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parsed = json.loads(lr.stdout)
        res["llama_bench"].append({"threads": t, "cmd": " ".join(cmd), "results": parsed, "host_after": host_snapshot()})
        for row in parsed:
            print(f"llama-bench {t}T p={row['n_prompt']} n={row['n_gen']}: {row['avg_ts']:.2f} ± {row['stddev_ts']:.2f} tok/s")

    res["host_after"] = host_snapshot()
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
