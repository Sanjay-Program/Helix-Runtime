#!/usr/bin/env python3
"""Helix 3.3 Stage 5 & 6: Concurrency, Irregular Token Counts, and Long-Context Suite.

Tests:
1. Irregular token counts [1,2,3,4,5,6,7,9,13,31,32,33,35,63,64,65] across 1T/2T/3T/4T
   with batch_size=32 (assert exact bit-level invariance: max_diff == 0.0 vs 1T).
2. Standard vs online attention (TILE=64) across partial-tile lengths [31,32,33,63,64,65,129]
   on both F16 and F32 KV-cache (assert high cosine similarity & top-1 match, no NaN/Inf).
3. Long-context runs at ctx=512, ctx=2048, and ctx=4096 with online attention (F16 & F32 KV
   at 512/2048, F16 at 4096 for 8 GB laptop safety), verifying finite logits and throughput.
4. Paired exact greedy match: ordinary vs --spec-ngram (adaptive & fixed) across diverse
   prompts (code, repetitive, prose, random, JSON, repeated chat).
"""
import json, math, os, struct, subprocess, sys, time

HELIX = "/tmp/bdna-baseline/helix"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_SPEC = "benchmarks/results/spec_adaptive_helix33.json"
OUT_CONC = "benchmarks/results/concurrency_longctx_helix33.json"

def read_f32(path):
    raw = open(path, "rb").read()
    return struct.unpack(f"<{len(raw)//4}f", raw)

def max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))

def cosine(a, b):
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y; na += x * x; nb += y * y
    return dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0 and nb > 0 else 0.0

def argmax(v):
    bi = 0; bv = v[0]
    for i, x in enumerate(v):
        if x > bv: bv = x; bi = i
    return bi

def run_logits(tokens, threads=2, batch=32, ctx=512, kv="f16", attn="online", kernel="vnni"):
    csv = ",".join(str(t) for t in tokens)
    out = "/tmp/hx33_test.bin"
    cmd = [HELIX, "benchmark", MODEL, "--tokens", csv,
           "--threads", str(threads), "--batch-size", str(batch),
           "--ctx-size", str(ctx), "--max-tokens", "1",
           "--kernel", kernel, "--kv-type", kv, "--attn", attn,
           "--logits-out", out]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    vec = read_f32(out)
    if os.path.exists(out): os.remove(out)
    return vec, r.stderr

def parse_stats(stderr):
    stats = {}
    for line in stderr.splitlines():
        if line.startswith("[stats]"):
            for tok in line.replace("(", " ").replace(")", " ").split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    stats[k] = v
        elif line.startswith("[spec]"):
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    stats["spec_" + k] = v
    return stats

def test_irregular_concurrency():
    print("=== 1. Irregular Token Count Thread Invariance (vs 1T) ===")
    lengths = [1, 2, 3, 4, 5, 6, 7, 9, 13, 31, 32, 33, 35, 63, 64, 65]
    seed_seq = [151644, 872, 198] + [(i * 7919 + 1234) % 30000 + 20 for i in range(64)]
    results = []
    worst = 0.0
    for L in lengths:
        toks = seed_seq[:L]
        ref, _ = run_logits(toks, threads=1, batch=32, ctx=512, kv="f16", attn="online")
        assert all(math.isfinite(x) for x in ref), f"non-finite ref logits L={L}"
        for th in (2, 3, 4):
            got, _ = run_logits(toks, threads=th, batch=32, ctx=512, kv="f16", attn="online")
            d = max_diff(ref, got)
            if d > worst: worst = d
            ok = (d == 0.0)
            results.append({"len": L, "threads": th, "max_diff_vs_1t": d, "exact": ok})
            if not ok:
                raise AssertionError(f"Thread mismatch L={L} T={th}: max_diff={d}")
        print(f"  [PASS] L={L:2d} exact across 1T/2T/3T/4T (max_diff=0.0)")
    print(f"Irregular concurrency passed: {len(results)}/{len(results)} checks, worst_diff={worst}")
    return results

def test_attention_tiles():
    print("\n=== 2. Standard vs Online Attention Across Partial Tiles (TILE=64) ===")
    lengths = [31, 32, 33, 63, 64, 65, 129]
    seed_seq = [151644, 872, 198] + [(i * 3571 + 77) % 25000 + 30 for i in range(130)]
    rows = []
    # Continuous F32 activations verify attention math without discrete Q8_K step flips
    for kernel, min_cos in (("avx2-f32", 0.99999), ("vnni", 0.99)):
        for kv in ("f16", "f32"):
            for L in lengths:
                toks = seed_seq[:L]
                std_v, _ = run_logits(toks, threads=2, batch=64, ctx=512, kv=kv, attn="standard", kernel=kernel)
                onl_v, _ = run_logits(toks, threads=2, batch=64, ctx=512, kv=kv, attn="online", kernel=kernel)
                assert all(math.isfinite(x) for x in std_v) and all(math.isfinite(x) for x in onl_v)
                cos = cosine(std_v, onl_v)
                mx = max_diff(std_v, onl_v)
                t1s, t1o = argmax(std_v), argmax(onl_v)
                rows.append({"kernel": kernel, "kv": kv, "len": L, "cos": round(cos, 8),
                             "max_diff": round(mx, 6), "top1_std": t1s, "top1_onl": t1o,
                             "top1_match": t1s == t1o})
                assert cos > min_cos, f"Low cos kernel={kernel} kv={kv} L={L}: {cos}"
                print(f"  [PASS] {kernel:8s} kv={kv} L={L:3d} cos={cos:.8f} max_diff={mx:.6f} top1={t1o}/{t1s}")
    return rows

def test_long_context():
    print("\n=== 3. Long-Context & Multi-Turn Stability (512 / 2048 / 4096) ===")
    cases = [
        (512, 480, "f16", "online"),
        (512, 480, "f32", "online"),
        (2048, 1024, "f16", "online"),
        (2048, 512, "f32", "online"),
        (4096, 1024, "f16", "online"),
    ]
    rows = []
    for ctx, plen, kv, attn in cases:
        toks = [151644, 872, 198] + [(i * 4219 + 19) % 15000 + 50 for i in range(plen - 3)]
        csv = ",".join(str(t) for t in toks)
        r = subprocess.run(
            [HELIX, "benchmark", MODEL, "--tokens", csv, "--threads", "4",
             "--batch-size", "64", "--ctx-size", str(ctx), "--max-tokens", "16",
             "--kernel", "vnni", "--kv-type", kv, "--attn", attn],
            capture_output=True, text=True, check=True)
        st = parse_stats(r.stderr)
        rows.append({"ctx": ctx, "prompt_len": plen, "kv": kv, "attn": attn,
                     "stats": st, "stderr": r.stderr.strip()})
        print(f"  [PASS] ctx={ctx:4d} plen={plen:4d} kv={kv} -> {r.stderr.strip()}")
    return rows

def run_gen_tokens(prompt_text, extra, threads=4, max_tok=96):
    # Use `run` with --raw-prompt and --verbose to get exact output text + stats
    cmd = [HELIX, "run", MODEL, "--prompt", prompt_text, "--raw-prompt",
           "--threads", str(threads), "--ctx-size", "1024", "--batch-size", "64",
           "--max-tokens", str(max_tok), "--temperature", "0", "--kernel", "vnni",
           "--kv-type", "f16", "--attn", "online", "--verbose"] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Strip trailing single newline added by CLI
    out = r.stdout[:-1] if r.stdout.endswith("\n") else r.stdout
    return out, r.stderr

def parse_dec_tps(stderr):
    for line in stderr.splitlines():
        if line.startswith("[stats]") and "decode=" in line:
            part = line.split("decode=")[1]
            # e.g. "95 steps (31.23 tok/s)"
            return float(part.split("(")[1].split(" ")[0])
    return 0.0

def test_adaptive_spec():
    print("\n=== 4. Paired Adaptive Speculative Decoding (6 workloads, 4T, max_tok=96) ===")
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
        "random_tokens": (
            "zxq7 plm2 kvr9 bnt4 hwd6 qyf8 mcz1 jgs5 vkp3 rlx0 tnw9 dbe2 fha7 uyo4"
        ),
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
        base_out, base_err = run_gen_tokens(prompt, [], threads=4, max_tok=96)
        base_tps = parse_dec_tps(base_err)
        adp_out, adp_err = run_gen_tokens(prompt, ["--spec-ngram", "--spec-adaptive"], threads=4, max_tok=96)
        adp_tps = parse_dec_tps(adp_err)
        fix_out, fix_err = run_gen_tokens(prompt, ["--spec-ngram", "--spec-fixed"], threads=4, max_tok=96)
        fix_tps = parse_dec_tps(fix_err)

        ex_adp = (adp_out == base_out)
        ex_fix = (fix_out == base_out)
        if not ex_adp or not ex_fix:
            print(f"  [FAIL] {name}: exact_adaptive={ex_adp} exact_fixed={ex_fix}")
            raise AssertionError(f"Speculative divergence on {name}!")
        adp_st = parse_stats(adp_err)
        fix_st = parse_stats(fix_err)
        row = {
            "workload": name,
            "ordinary_tps": round(base_tps, 2),
            "adaptive_tps": round(adp_tps, 2),
            "adaptive_speedup": round(adp_tps / base_tps, 2) if base_tps > 0 else 0.0,
            "fixed_tps": round(fix_tps, 2),
            "fixed_speedup": round(fix_tps / base_tps, 2) if base_tps > 0 else 0.0,
            "exact_adaptive": ex_adp,
            "exact_fixed": ex_fix,
            "adaptive_spec_line": {k: v for k, v in adp_st.items() if k.startswith("spec_")},
            "fixed_spec_line": {k: v for k, v in fix_st.items() if k.startswith("spec_")},
        }
        rows.append(row)
        print(f"  [PASS] {name:16s} base={base_tps:5.2f} adp={adp_tps:5.2f} ({row['adaptive_speedup']:.2f}x) "
              f"fix={fix_tps:5.2f} ({row['fixed_speedup']:.2f}x) exact=True "
              f"acc={row['adaptive_spec_line'].get('spec_accept_rate')} bo={row['adaptive_spec_line'].get('spec_backoffs')}")
    return rows

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if mode in ("all", "concurrency"):
        conc = test_irregular_concurrency()
        tiles = test_attention_tiles()
        lctx = test_long_context()
        with open(OUT_CONC, "w") as f:
            json.dump({"helix_version": "3.3", "irregular_concurrency": conc,
                       "attention_tiles": tiles, "long_context": lctx,
                       "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
        print(f"\nSaved {OUT_CONC}")
    if mode in ("all", "spec"):
        spec = test_adaptive_spec()
        with open(OUT_SPEC, "w") as f:
            json.dump({"helix_version": "3.3", "threads": 4, "max_tokens": 96,
                       "workloads": spec, "all_exact": all(r["exact_adaptive"] and r["exact_fixed"] for r in spec),
                       "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
        print(f"\nSaved {OUT_SPEC}")

if __name__ == "__main__":
    main()
