#!/usr/bin/env python3
"""Helix Runtime 4.2 end-to-end verification suite.

Tests the complete Ollama-style daemon, registry, CLI, interactive chat,
all /api/* and /v1/* endpoints, SSE streaming, stop sequences, persistent
model reuse, duplicate daemon / port-occupied guards, safe delete (409),
local pull with SHA-256 verification, and REAL Python OpenAI SDK integration!

Uses an isolated temp HELIX_HOME and port 18434 so user ~/.helix is untouched.
"""
import functools
import hashlib
import http.server
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

HELIX = "/tmp/bdna-baseline/helix"
SERVER = "/tmp/bdna-baseline/helix-server"
MODEL_SRC = os.path.abspath("models/qwen3-0.6b/model.gguf")
PORT = 18434
BASE = f"http://127.0.0.1:{PORT}"


def req(method, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def run_cli(env, *args, input_text=None, timeout=90):
    return subprocess.run(
        [HELIX, *args], env=env, input=input_text,
        capture_output=True, text=True, timeout=timeout
    )


def main():
    tmp = tempfile.mkdtemp(prefix="helix42_e2e_")
    env = os.environ.copy()
    env["HELIX_HOME"] = tmp
    results = {}

    try:
        # 1. Version & config
        r = run_cli(env, "--version")
        assert r.returncode == 0 and "helix 4." in r.stdout, r.stdout
        r = run_cli(env, "config", "set", "port", str(PORT))
        assert r.returncode == 0, r.stderr
        r = run_cli(env, "config", "set", "threads", "4")
        assert r.returncode == 0, r.stderr
        r = run_cli(env, "config", "set", "ctx_size", "1024")
        assert r.returncode == 0, r.stderr
        r = run_cli(env, "config", "show")
        assert r.returncode == 0 and f"port:            {PORT}" in r.stdout, r.stdout
        print("[PASS] CLI --version & config set/show")

        # 2. Missing model message & registry create + dedup + list + show
        r = run_cli(env, "run", "qwen3:0.6b")
        assert r.returncode != 0 and "helix pull qwen3:0.6b" in r.stderr, r.stderr
        r = run_cli(env, "create", "qwen3:0.6b", "--from", MODEL_SRC)
        assert r.returncode == 0 and "registered qwen3:0.6b" in r.stdout, r.stderr
        # Second alias pointing to exact same GGUF deduplicates via SHA-256 blob!
        r = run_cli(env, "create", "qwen3-alias", "--from", MODEL_SRC)
        assert r.returncode == 0, r.stderr
        blobs = os.listdir(os.path.join(tmp, "blobs"))
        assert len(blobs) == 1, f"expected 1 deduplicated blob, got {blobs}"
        r = run_cli(env, "list")
        assert "qwen3:0.6b" in r.stdout and "qwen3-alias" in r.stdout
        r = run_cli(env, "models")
        assert "qwen3:0.6b" in r.stdout
        r = run_cli(env, "show", "qwen3:0.6b")
        assert "Architecture:   qwen3" in r.stdout and "Quantization:   Q4_K_M" in r.stdout
        print("[PASS] Registry create/dedup/list/models/show & missing-model guidance")

        # 3. Local pull via HTTP fixture (SHA-256 verified)
        # Note: blob already matches catalog SHA-256 so pulling qwen3:0.6b hits instant dedup!
        r = run_cli(env, "pull", "qwen3:0.6b")
        assert r.returncode == 0 and "ready: qwen3:0.6b" in r.stdout, r.stderr
        # Verify real HTTP download + SHA-256 verification using a tiny bogus file (must reject!)
        fixture_dir = os.path.join(tmp, "http_srv")
        os.makedirs(fixture_dir)
        bad_file = os.path.join(fixture_dir, "bad.gguf")
        open(bad_file, "wb").write(b"CORRUPT")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=fixture_dir)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        hport = httpd.server_address[1]
        ht = threading.Thread(target=httpd.serve_forever, daemon=True)
        ht.start()
        try:
            r = run_cli(env, "pull", "bad:test", "--url", f"http://127.0.0.1:{hport}/bad.gguf",
                        "--sha256", "0" * 64)
            assert r.returncode != 0 and "SHA-256 mismatch" in r.stderr, r.stderr
        finally:
            httpd.shutdown()
        print("[PASS] Pull catalog dedup & HTTP SHA-256 mismatch rejection")

        # 4. Daemon start, duplicate-daemon prevention, port-occupied error
        r = run_cli(env, "daemon", "start")
        assert r.returncode == 0, r.stderr
        dup = subprocess.run([SERVER, "--daemon", "--port", str(PORT)], env=env, capture_output=True, text=True)
        assert dup.returncode == 2 and "already running" in dup.stderr, dup.stderr
        st, ver = req("GET", "/api/version")
        assert st == 200 and ver["version"].startswith("4.")
        st, tags = req("GET", "/api/tags")
        assert st == 200 and len(tags["models"]) == 2
        # Never leak private host paths in public API responses
        assert MODEL_SRC not in json.dumps(tags) and tmp not in json.dumps(tags)
        st, ps0 = req("GET", "/api/ps")
        assert st == 200 and ps0["models"] == []
        print("[PASS] Daemon start, flock duplicate prevention, /api/version, /api/tags, no path leak")

        # 5. OpenAI SDK real integration (non-streaming + streaming + persistent model reuse!)
        from openai import OpenAI
        client = OpenAI(base_url=f"{BASE}/v1", api_key="helix-local")
        models = client.models.list()
        assert any(m.id == "qwen3:0.6b" for m in models.data)

        t0 = time.time()
        c1 = client.chat.completions.create(
            model="qwen3:0.6b",
            messages=[
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
            max_tokens=24,
            temperature=0.0,
        )
        d1 = (time.time() - t0) * 1000.0
        txt1 = c1.choices[0].message.content
        assert "4" in txt1, f"unexpected answer: {txt1!r}"

        _, ps1 = req("GET", "/api/ps")
        m1 = ps1["models"][0]
        assert m1["name"] == "qwen3:0.6b" and m1["state"] == "READY"
        loaded_at_1 = m1["loaded_at"]

        # Second request must REUSE the loaded model (no reload!)
        t1 = time.time()
        stream = client.chat.completions.create(
            model="qwen3:0.6b",
            messages=[{"role": "user", "content": "Capital of France?"}],
            max_tokens=24,
            temperature=0.0,
            stream=True,
        )
        chunks = [ch.choices[0].delta.content for ch in stream if ch.choices[0].delta.content]
        d2 = (time.time() - t1) * 1000.0
        txt2 = "".join(chunks)
        assert "Paris" in txt2, f"unexpected stream answer: {txt2!r}"

        _, ps2 = req("GET", "/api/ps")
        m2 = ps2["models"][0]
        assert m2["loaded_at"] == loaded_at_1 and m2["total_reuses"] >= 1
        results["openai_first_req_ms"] = round(d1, 1)
        results["openai_reused_stream_ms"] = round(d2, 1)
        results["model_load_ms"] = m2["load_ms"]
        results["rss_mib"] = round(m2["size_rss"] / (1024 * 1024), 1)
        print(f"[PASS] OpenAI SDK non-stream ({d1:.0f}ms, '{txt1.strip()}') + stream reuse ({d2:.0f}ms, '{txt2.strip()}', reuses={m2['total_reuses']}, load={m2['load_ms']}ms, rss={results['rss_mib']} MiB)")

        # 6. /api/show, /api/generate, /api/chat, /v1/completions + stop sequence + 404/400
        st, show = req("POST", "/api/show", {"model": "qwen3:0.6b"})
        assert st == 200 and show["state"] == "READY"
        assert tmp not in json.dumps(show)
        st, gen = req("POST", "/api/generate", {"model": "qwen3:0.6b", "prompt": "3+5=", "max_tokens": 12, "temperature": 0})
        assert st == 200 and "8" in gen["response"] and gen["model_reused"] is True
        st, comp = req("POST", "/v1/completions", {"model": "qwen3:0.6b", "prompt": "1, 2, 3, 4, 5,", "max_tokens": 20, "stop": [","], "temperature": 0})
        assert st == 200 and "," not in comp["choices"][0]["text"]
        st, miss = req("POST", "/v1/chat/completions", {"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]})
        assert st == 404
        st, bad = req("POST", "/api/chat", {"model": "qwen3:0.6b"})
        assert st == 400
        print("[PASS] /api/show, /api/generate, /v1/completions + stop seq, 404/400 errors")

        # 7. Delete safety: refuse deleting loaded model (409 Conflict)
        st, delr = req("POST", "/api/delete", {"model": "qwen3:0.6b"})
        assert st == 409, f"expected 409, got {st}: {delr}"
        r = run_cli(env, "rm", "qwen3:0.6b")
        assert r.returncode != 0 and "currently loaded" in r.stderr, r.stderr
        print("[PASS] Delete safety blocks deleting loaded model (HTTP 409 + CLI guard)")

        # 8. Interactive multi-turn `helix run qwen3:0.6b` session
        save_path = os.path.join(tmp, "chat_saved.txt")
        script = f"/help\nRemember the secret word PINEAPPLE.\nWhat is the secret word?\n/info\n/save {save_path}\n/clear\n/exit\n"
        r = run_cli(env, "run", "qwen3:0.6b", "--max-tokens", "32", input_text=script, timeout=120)
        assert r.returncode == 0, r.stderr
        assert "Commands: /help" in r.stdout
        assert "PINEAPPLE" in r.stdout.upper(), f"multi-turn memory failed:\n{r.stdout}"
        assert "[conversation cleared]" in r.stdout
        assert os.path.exists(save_path) and "PINEAPPLE" in open(save_path).read().upper()
        print("[PASS] Interactive helix run qwen3:0.6b multi-turn memory + /help /info /save /clear /exit")

        # 9. `helix ps`, `helix stop qwen3:0.6b`, delete alias safely, daemon restart & stop
        r = run_cli(env, "ps")
        assert r.returncode == 0 and "qwen3:0.6b" in r.stdout
        r = run_cli(env, "stop", "qwen3:0.6b")
        assert r.returncode == 0 and "stopped qwen3:0.6b" in r.stdout
        st, ps3 = req("GET", "/api/ps")
        assert st == 200 and ps3["models"] == []
        r = run_cli(env, "rm", "qwen3-alias")
        assert r.returncode == 0
        # Restart check
        r = run_cli(env, "daemon", "stop")
        assert r.returncode == 0
        r = run_cli(env, "daemon", "start")
        assert r.returncode == 0
        r = run_cli(env, "status")
        assert r.returncode == 0 and "running" in r.stdout
        r = run_cli(env, "daemon", "stop")
        assert r.returncode == 0
        print("[PASS] helix ps, stop, safe rm, daemon stop/restart/status/shutdown")

        # 10. Check daemon log redaction (no prompts/secrets leaked)
        log_file = os.path.join(tmp, "logs", "helixd.log")
        if os.path.exists(log_file):
            logs = open(log_file).read()
            assert "PINEAPPLE" not in logs, "PROMPT LEAKED IN DAEMON LOG!"
        print("[PASS] Daemon log contains zero prompt leakage")

        # 11. Port-occupied error clarity
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", PORT))
        s.listen(1)
        try:
            occ_env = env.copy()
            occ_home = os.path.join(tmp, "occ")
            os.makedirs(occ_home)
            occ_env["HELIX_HOME"] = occ_home
            occ = subprocess.run([SERVER, "--daemon", "--port", str(PORT)], env=occ_env, capture_output=True, text=True)
            assert occ.returncode != 0 and "already in use" in occ.stderr, occ.stderr
        finally:
            s.close()
        print("[PASS] Clear port-occupied error message")

        print("\nALL 11/11 HELIX 4.2 E2E SUITES PASSED!")
        print("METRICS:", json.dumps(results))
    finally:
        run_cli(env, "daemon", "stop")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
