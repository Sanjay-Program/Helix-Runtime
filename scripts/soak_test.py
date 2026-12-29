#!/usr/bin/env python3
"""Scalable soak/stress test for helix-server (supports 24h runs via --duration-sec 86400)."""
import argparse, json, signal, statistics, subprocess, time, urllib.error, urllib.request

def call(base, method, path, body=None, key="soak-key"):
    hdrs = {"Authorization": f"Bearer {key}"}
    data = json.dumps(body).encode() if body is not None else None
    if data: hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")

def pct(vals, p):
    if not vals: return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/tmp/bdna-baseline/helix-server")
    ap.add_argument("--model", default="models/qwen3-0.6b/model.gguf")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--duration-sec", type=int, default=20)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    p = subprocess.Popen(
        [args.bin, "--model", args.model, "--port", str(args.port), "--threads", "2",
         "--ctx-size", "512", "--admin-keys", "soak-key", "--rate-limit-rpm", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        for _ in range(60):
            try:
                if call(base, "GET", "/ready")[0] == 200: break
            except Exception: pass
            time.sleep(0.25)

        t0 = time.time()
        ok = bad = unexpected = 0
        lats = []
        rss_samples = []
        while time.time() - t0 < args.duration_sec:
            ts = time.monotonic()
            st, _ = call(base, "POST", "/v1/completions", {"model": "helix-qwen3", "prompt": "Count: 1, 2, 3,", "max_tokens": 8, "temperature": 0})
            lats.append((time.monotonic() - ts) * 1000.0)
            if st == 200: ok += 1
            else: unexpected += 1
            st2, _ = call(base, "POST", "/v1/completions", {"model": "nope", "prompt": "x"})
            if st2 == 404: bad += 1
            else: unexpected += 1
            if (ok + bad) % 20 == 0:
                sa, adm = call(base, "GET", "/v1/admin/status")
                if sa == 200:
                    rss_samples.append(json.loads(adm)["memory"]["rss_bytes"] / 1048576.0)

        elapsed = time.time() - t0
        _, adm = call(base, "GET", "/v1/admin/status")
        j = json.loads(adm)
        rss_final = j["memory"]["rss_bytes"] / 1048576.0
        report = {
            "duration_sec": round(elapsed, 2),
            "ok_requests": ok,
            "expected_404": bad,
            "unexpected_errors": unexpected,
            "rps": round(ok / elapsed, 2) if elapsed > 0 else 0.0,
            "p50_ms": round(statistics.median(lats), 1) if lats else 0.0,
            "p95_ms": round(pct(lats, 0.95), 1),
            "p99_ms": round(pct(lats, 0.99), 1),
            "rss_final_mib": round(rss_final, 1),
            "rss_samples_mib": [round(x, 1) for x in rss_samples],
            "kv_used_blocks": j["scheduler"]["kv_used_blocks"],
            "note": "Local short soak only; 24-hour soak test (86400s) NOT RUN on dev laptop.",
        }
        assert unexpected == 0 and j["scheduler"]["kv_used_blocks"] == 0, report
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(report, f, indent=2)
        print(f"SOAK PASS ({report['duration_sec']}s): ok={ok} exp404={bad} rps={report['rps']} "
              f"P50={report['p50_ms']}ms P95={report['p95_ms']}ms P99={report['p99_ms']}ms "
              f"rss={report['rss_final_mib']}MiB kv_used={report['kv_used_blocks']}")
    finally:
        p.send_signal(signal.SIGTERM)
        p.communicate(timeout=10)

if __name__ == "__main__":
    main()
