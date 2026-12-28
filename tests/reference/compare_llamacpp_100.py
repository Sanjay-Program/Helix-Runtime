#!/usr/bin/env python3
"""Helix 3.2 Stage 6: 100-case direct logit comparison vs external libllama.so.0.0.8737.

Tests 100 diverse token sequences (short, medium, long, math, code, chat,
repeated patterns, multilingual-like token ranges, boundary positions, pseudo-random).
Reports cosine min/median/mean, MAE, max_abs_err, top-1 %, top-5 overlap, and failures.
"""
import json, math, os, random, statistics, struct, subprocess, time

HELIX = "/tmp/bdna-baseline/helix"
LLAMA_DUMP = "/tmp/llama_dump_logits"
MODEL = "models/qwen3-0.6b/model.gguf"
OUT_JSON = "benchmarks/results/logit_parity_100_helix32.json"

def read_f32(path):
    raw = open(path, "rb").read()
    return struct.unpack(f"<{len(raw)//4}f", raw)

def metrics(ref, got):
    n = len(ref)
    max_abs = 0.0
    sum_abs = 0.0
    dot = nr = ng = 0.0
    for a, b in zip(ref, got):
        d = abs(a - b)
        if d > max_abs: max_abs = d
        sum_abs += d
        dot += a * b
        nr += a * a
        ng += b * b
    cos = dot / (math.sqrt(nr) * math.sqrt(ng)) if nr > 0 and ng > 0 else 0.0
    t5r = sorted(range(n), key=lambda i: ref[i], reverse=True)[:5]
    t5g = sorted(range(n), key=lambda i: got[i], reverse=True)[:5]
    return cos, max_abs, sum_abs / n, t5r[0], t5g[0], len(set(t5r) & set(t5g))

def build_cases():
    rng = random.Random(32032)
    cases = []
    # 1. Fixed structured chat/math/code prompts (20 cases)
    seeds = [
        [151644,872,198,32,5989,702,220,16,17,39714,323,19036,220,20,13,2585,1657,6896,30,151645,198,151644,77091,198,151667,271,151668,271],
        [151644,872,198,74763,1128,264,13275,374,304,4285,4128,13,151645,198,151644,77091,198,151667,271,151668,271],
        [151644,872,198,3838,374,220,17,10,17,30,151645,198,151644,77091,198,151667,271,151668,271],
        [151644,872,198,785,6722,315,9625,374,151645,198,151644,77091,198],
        [151644,872,198,7985,264,356,729,429,11527,1378,24339,13,151645,198,151644,77091,198,151667,271,151668,271],
        [9707, 11, 1246, 525, 498, 30],
        [12800, 198, 256, 755, 198],
        [16, 10, 16, 284],
        [15, 10, 15, 284],
        [785, 6722, 315, 9625, 374],
    ]
    for i, s in enumerate(seeds):
        cases.append((f"structured_{i}", s))
    for i in range(10):
        # variable prefixes of seed 0 (sequence positions 5..28)
        k = 5 + i * 2
        cases.append((f"prefix_{k}", seeds[0][:k]))
    # 2. Single-token & 2-token edge cases (15 cases)
    for i, tid in enumerate([1, 16, 32, 100, 220, 271, 785, 1000, 5000, 12345, 50000, 100000, 151644, 151645, 151667]):
        cases.append((f"single_{tid}", [tid]))
    # 3. Short random sequences len 2..12 (30 cases)
    for i in range(30):
        L = rng.randint(2, 12)
        cases.append((f"short_rnd_{i}", [rng.randint(10, 40000) for _ in range(L)]))
    # 4. Medium sequences len 16..48 (20 cases)
    for i in range(20):
        L = rng.randint(16, 48)
        toks = [151644, 872, 198] + [rng.randint(20, 30000) for _ in range(L - 3)]
        cases.append((f"med_rnd_{i}", toks))
    # 5. Repeated n-gram patterns len 32..96 (10 cases)
    for i in range(10):
        pat = [rng.randint(20, 20000) for _ in range(rng.randint(4, 10))]
        reps = rng.randint(4, 8)
        cases.append((f"repeat_{i}", (pat * reps)[:96]))
    # 6. Long sequences len 64..160 (5 cases)
    for i, L in enumerate([64, 80, 96, 128, 160]):
        toks = [151644, 872, 198] + [rng.randint(20, 20000) for _ in range(L - 3)]
        cases.append((f"long_{L}", toks))
    assert len(cases) == 100, f"expected 100 got {len(cases)}"
    return cases

def main():
    # Fast persistent test: batch via python ctypes or sequential CLI calls?
    # Note: 100 CLI calls * ~0.6s load = ~60s total (very fast and completely clean/isolated!)
    cases = build_cases()
    t0 = time.time()
    cosines, maes, maxes, top5s = [], [], [], []
    top1_hits = 0
    failures = []
    rows = []

    for idx, (name, toks) in enumerate(cases):
        csv = ",".join(str(x) for x in toks)
        rb, hb = "/tmp/ll100.bin", "/tmp/hx100.bin"
        subprocess.run([LLAMA_DUMP, MODEL, csv, rb, "2", "0"], capture_output=True, check=True)
        subprocess.run([HELIX, "benchmark", MODEL, "--tokens", csv, "--threads", "2",
                        "--ctx-size", "512", "--batch-size", "64", "--max-tokens", "1",
                        "--kernel", "vnni", "--kv-type", "f16", "--attn", "online",
                        "--logits-out", hb], capture_output=True, check=True)
        cos, mx, mae, t1r, t1g, t5 = metrics(read_f32(rb), read_f32(hb))
        cosines.append(cos); maes.append(mae); maxes.append(mx); top5s.append(t5)
        ok = (t1r == t1g)
        if ok: top1_hits += 1
        else: failures.append({"name": name, "len": len(toks), "cos": round(cos, 6), "top1_ref": t1r, "top1_got": t1g, "top5": t5})
        rows.append({"name": name, "len": len(toks), "cos": round(cos, 6), "max_abs": round(mx, 4), "mae": round(mae, 4), "top1_match": ok, "top5": t5})
        if (idx + 1) % 20 == 0 or not ok:
            print(f"[{idx+1:3d}/100] {name:16s} L={len(toks):3d} cos={cos:.6f} mae={mae:.4f} t1={t1g}/{t1r}({ok}) t5={t5}/5")

    for p in ("/tmp/ll100.bin", "/tmp/hx100.bin"):
        if os.path.exists(p): os.remove(p)

    summary = {
        "n_cases": 100,
        "attn_mode": "online",
        "kv_type": "f16",
        "elapsed_s": round(time.time() - t0, 1),
        "top1_agree": top1_hits,
        "top1_pct": round(100.0 * top1_hits / 100.0, 1),
        "cos_min": round(min(cosines), 6),
        "cos_median": round(statistics.median(cosines), 6),
        "cos_mean": round(statistics.mean(cosines), 6),
        "mae_median": round(statistics.median(maes), 4),
        "mae_mean": round(statistics.mean(maes), 4),
        "max_abs_worst": round(max(maxes), 4),
        "top5_mean": round(statistics.mean(top5s), 2),
        "failures": failures,
        "cases": rows,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSUMMARY: {top1_hits}/100 top1 ({summary['top1_pct']}%), "
          f"cos min={summary['cos_min']} med={summary['cos_median']} mean={summary['cos_mean']}, "
          f"mae med={summary['mae_median']}, top5 mean={summary['top5_mean']}/5, "
          f"failures={len(failures)}, elapsed={summary['elapsed_s']}s")
    print(f"Saved {OUT_JSON}")

if __name__ == "__main__":
    main()
