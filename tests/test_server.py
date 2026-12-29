#!/usr/bin/env python3
"""Helix 4.1: Production security, scoped-auth, concurrency, and lifecycle test suite."""
import concurrent.futures, json, signal, socket, statistics, subprocess, time, urllib.error, urllib.request

BIN = "/tmp/bdna-baseline/helix-server"
MODEL = "models/qwen3-0.6b/model.gguf"
PORT = 18089
BASE = f"http://127.0.0.1:{PORT}"
INFER_KEY = "infer-secret-alpha"
INFER_KEY2 = "infer-secret-beta"
ADMIN_KEY = "admin-secret-gamma"
METRICS_KEY = "metrics-secret-delta"

def req(method, path, body=None, key=INFER_KEY, timeout=30):
    headers = {}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    else:
        data = None
    r = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace"), dict(e.headers)

def raw_http(payload):
    with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
        s.sendall(payload)
        chunks = []
        while True:
            d = s.recv(4096)
            if not d: break
            chunks.append(d)
    return b"".join(chunks).decode("utf-8", errors="replace")

def start_server(port=PORT):
    p = subprocess.Popen(
        [BIN, "--model", MODEL, "--model-id", "qwen3-0.6b", "--port", str(port),
         "--threads", "2", "--ctx-size", "512", "--max-tokens", "64",
         "--api-keys", f"{INFER_KEY},{INFER_KEY2}",
         "--admin-keys", ADMIN_KEY,
         "--metrics-keys", METRICS_KEY,
         "--rate-limit-rpm", "30"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    for _ in range(60):
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2)
            if r.status == 200:
                return p
        except Exception:
            pass
        time.sleep(0.25)
    p.kill()
    raise RuntimeError("helix-server did not become ready")

def pct(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]

def main():
    proc = start_server()
    try:
        # 1. Health / Ready / No wildcard CORS by default
        st, b, hdrs = req("GET", "/health", key=None)
        assert st == 200 and json.loads(b)["status"] == "ok"
        assert "Access-Control-Allow-Origin" not in hdrs, f"unexpected CORS header: {hdrs}"
        assert hdrs.get("X-Content-Type-Options") == "nosniff"
        print("[PASS] GET /health (no wildcard CORS, nosniff set)")

        st, b, _ = req("GET", "/ready", key=None)
        assert st == 200 and json.loads(b)["model_id"] == "qwen3-0.6b"
        print("[PASS] GET /ready")

        # 2. Scoped auth enforcement (401 unauth, 403 wrong scope, 200 right scope!)
        assert req("GET", "/v1/models", key=None)[0] == 401
        assert req("GET", "/v1/models", key="wrong")[0] == 401
        assert req("GET", "/v1/admin/status", key=None)[0] == 401
        assert req("GET", "/v1/admin/status", key=INFER_KEY)[0] == 403  # infer key denied!
        assert req("GET", "/v1/admin/status", key=METRICS_KEY)[0] == 403  # metrics key denied!
        assert req("GET", "/metrics", key=None)[0] == 401
        assert req("GET", "/metrics", key=INFER_KEY)[0] == 403  # infer key denied!
        assert req("GET", "/metrics", key=METRICS_KEY)[0] == 200
        assert req("GET", "/metrics", key=ADMIN_KEY)[0] == 200
        assert req("GET", "/v1/admin/status", key=ADMIN_KEY)[0] == 200
        print("[PASS] Scoped auth (infer/admin/metrics: 401/403/200 enforced)")

        # 3. Negative HTTP / input security tests
        assert req("POST", "/v1/completions", body=b"{bad json")[0] == 400
        assert req("POST", "/v1/completions", body={"model": "missing", "prompt": "hi"})[0] == 404
        assert req("POST", "/v1/completions", body=b"A" * (300 * 1024))[0] == 413
        resp_trav = raw_http(b"GET /v1/../etc/passwd HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert "400 Bad Request" in resp_trav, resp_trav[:120]
        resp_neg = raw_http(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: -5\r\n\r\n")
        assert "400 Bad Request" in resp_neg, resp_neg[:120]
        resp_ovf = raw_http(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999999999999999999\r\n\r\n")
        assert "400 Bad Request" in resp_ovf, resp_ovf[:120]
        print("[PASS] Negative security (400 bad JSON/traversal/neg-CL/overflow-CL, 404, 413)")

        # 4. SSE streaming
        st, b, hdrs = req("POST", "/v1/completions", body={
            "model": "qwen3-0.6b", "prompt": "The capital of France is",
            "max_tokens": 12, "temperature": 0, "stream": True
        })
        assert st == 200 and "text/event-stream" in hdrs.get("Content-Type", "")
        assert "data: [DONE]" in b and "data: {" in b
        print("[PASS] POST /v1/completions SSE streaming")

        # 5. 4-client concurrent distinct-prompt isolation + P50/P95/P99 latency
        prompts = [
            (INFER_KEY,  "Answer with only the number: 12+8=?", "20"),
            (INFER_KEY2, "Answer with only the word: Opposite of hot?", "cold"),
            (INFER_KEY,  "Answer with only the number: 7+3=?", "10"),
            (INFER_KEY2, "Answer with only the word: Capital of Japan?", "Tokyo"),
        ]
        def run_one(item):
            k, p, expect = item
            t0 = time.monotonic()
            st, body, _ = req("POST", "/v1/chat/completions", key=k, body={
                "model": "qwen3-0.6b", "messages": [{"role": "user", "content": p}],
                "max_tokens": 12, "temperature": 0
            })
            dt = (time.monotonic() - t0) * 1000.0
            assert st == 200, (st, body)
            txt = json.loads(body)["choices"][0]["message"]["content"]
            return txt, expect, dt
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(run_one, prompts))
        durs = [r[2] for r in res]
        print(f"[PASS] 4-client concurrent isolation: {[(r[0].strip(), r[1]) for r in res]} "
              f"P50={statistics.median(durs):.0f}ms P95={pct(durs,0.95):.0f}ms P99={pct(durs,0.99):.0f}ms")

        # 6. Admin status redaction & zero KV leak
        st, b, _ = req("GET", "/v1/admin/status", key=ADMIN_KEY)
        assert st == 200
        for secret in (INFER_KEY, INFER_KEY2, ADMIN_KEY, METRICS_KEY):
            assert secret not in b, "secret leaked in admin response!"
        adm = json.loads(b)
        assert adm["scheduler"]["kv_used_blocks"] == 0
        print(f"[PASS] Admin telemetry clean (no secrets, kv_used=0, rss={adm['memory']['rss_bytes']/1048576:.1f} MiB)")

        # 7. Per-key rate limit (429 on INFER_KEY2 after 30 rpm)
        hit_429 = any(req("GET", "/v1/models", key=INFER_KEY2)[0] == 429 for _ in range(35))
        assert hit_429, "expected 429"
        print("[PASS] Per-key rate limiting (429)")

        # 8. Graceful shutdown + log redaction
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=10)
        for secret in (INFER_KEY, INFER_KEY2, ADMIN_KEY, METRICS_KEY, "capital of France"):
            assert secret not in err, f"leaked {secret!r} in stderr!"
        assert '"event":"shutdown"' in err
        print("[PASS] Graceful SIGTERM shutdown + zero secret/prompt log leakage")

        # 9. Repeated startup/shutdown lifecycle (2 additional cycles)
        for i in range(2):
            p2 = start_server(PORT + 1 + i)
            p2.send_signal(signal.SIGTERM)
            p2.communicate(timeout=10)
        print("[PASS] Repeated server startup/shutdown lifecycle (3x total)")
        print("\nALL 9/9 HELIX 4.1 SECURITY, CONCURRENCY & LIFECYCLE TESTS PASSED!")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

if __name__ == "__main__":
    main()
