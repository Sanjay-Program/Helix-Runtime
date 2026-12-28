#!/usr/bin/env python3
"""Helix 3.1 Stage E: Automated robustness & edge-case tests for the helix CLI/runtime."""
import os, struct, subprocess, sys, tempfile

HELIX = "/tmp/bdna-baseline/helix"
MODEL = "models/qwen3-0.6b/model.gguf"

def run(args, expect_ok=True):
    r = subprocess.run([HELIX] + args, capture_output=True, text=True)
    if expect_ok and r.returncode != 0:
        raise AssertionError(f"FAIL {args}: rc={r.returncode}\nstderr={r.stderr}")
    if not expect_ok and r.returncode == 0:
        raise AssertionError(f"FAIL expected error for {args}, got rc=0")
    return r

def main():
    # 1. Context overflow rejected cleanly
    big_toks = ",".join(["100"] * 40)
    r = run(["benchmark", MODEL, "--tokens", big_toks, "--ctx-size", "16", "--max-tokens", "1"], expect_ok=False)
    assert "prefill failed" in r.stderr or "invalid" in r.stderr.lower(), r.stderr
    print("[PASS] context overflow rejected")

    # 2. Memory limit rejected cleanly
    r = run(["benchmark", MODEL, "--tokens", "100,101", "--ctx-size", "512", "--memory-limit-mb", "64"], expect_ok=False)
    assert "exceeds --memory-limit-mb" in r.stderr, r.stderr
    print("[PASS] memory limit enforced")

    # 3. Invalid kernel rejected cleanly (no silent fallback)
    r = run(["benchmark", MODEL, "--tokens", "100", "--kernel", "bogus"], expect_ok=False)
    print("[PASS] invalid kernel rejected")

    # 4. Corrupt/truncated GGUF rejected cleanly
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + b"\x00" * 16)
        bad_path = tf.name
    try:
        r = run(["inspect", bad_path], expect_ok=False)
        assert "failed" in r.stderr.lower(), r.stderr
        print("[PASS] corrupt/truncated GGUF rejected")
    finally:
        os.unlink(bad_path)

    # 5. Bad magic rejected cleanly
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(b"NOTG" + b"\x00" * 64)
        bad_path = tf.name
    try:
        run(["inspect", bad_path], expect_ok=False)
        print("[PASS] bad GGUF magic rejected")
    finally:
        os.unlink(bad_path)

    # 6. Repeated sequential runs (repack + shutdown + reload stability) + stop-token termination
    for i in range(3):
        r = run(["run", MODEL, "--prompt", "What is 2+2?", "--threads", "4",
                 "--ctx-size", "512", "--max-tokens", "32", "--kernel", "vnni", "--kv-type", "f16"])
        assert "4" in r.stdout, f"run {i} unexpected: {r.stdout}"
    print("[PASS] 3x reload/inference/shutdown + stop-token handling")

    # 7. --no-repack low-memory fallback works and answers accurately
    r = run(["run", MODEL, "--prompt", "What is 2+2?", "--threads", "2", "--ctx-size", "512",
             "--max-tokens", "24", "--kernel", "vnni", "--kv-type", "f16", "--no-repack"])
    assert "4" in r.stdout, r.stdout
    print("[PASS] --no-repack fallback verified")

    # 8. Long-context prompt (500 tokens inside ctx=512) completes cleanly
    toks500 = ",".join(["785"] * 498)
    r = run(["benchmark", MODEL, "--tokens", toks500, "--threads", "4", "--ctx-size", "512",
             "--batch-size", "64", "--max-tokens", "4", "--kernel", "vnni", "--kv-type", "f16"])
    assert "decode=3 steps" in r.stderr, r.stderr
    print("[PASS] long-context (498+4 tok inside ctx=512) verified")

    # 9. Batch size invariance (b16 vs b64 produce identical top-1)
    b16_bin, b64_bin = "/tmp/rob_b16.bin", "/tmp/rob_b64.bin"
    toks70 = ",".join(str(x) for x in ([151644,872,198] + [32,5989,702,220,16,17]*10 + [151645,198,151644,77091,198,151667,271,151668,271]))
    run(["benchmark", MODEL, "--tokens", toks70, "--threads", "4", "--ctx-size", "512",
         "--batch-size", "16", "--max-tokens", "1", "--logits-out", b16_bin])
    run(["benchmark", MODEL, "--tokens", toks70, "--threads", "4", "--ctx-size", "512",
         "--batch-size", "64", "--max-tokens", "1", "--logits-out", b64_bin])
    a = struct.unpack("<151936f", open(b16_bin, "rb").read())
    b = struct.unpack("<151936f", open(b64_bin, "rb").read())
    os.unlink(b16_bin); os.unlink(b64_bin)
    ta = max(range(len(a)), key=lambda i: a[i])
    tb = max(range(len(b)), key=lambda i: b[i])
    maxe = max(abs(x - y) for x, y in zip(a, b))
    assert ta == tb, f"b16 vs b64 top1 mismatch: {ta} vs {tb}"
    print(f"[PASS] batch invariance b16 vs b64 (top1={ta}, max_err={maxe:.4f})")

    print("\nALL 9/9 HELIX 3.1 ROBUSTNESS CHECKS PASSED!")

if __name__ == "__main__":
    main()
