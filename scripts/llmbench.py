#!/usr/bin/env python3
# Harness benchmark Ollama CPU-only — reproducible, untuk publikasi.
# Pakai: python3 llmbench.py <model1,model2> <conc1,conc2,...> [num_predict] [reps] [label]
# Mengukur per-batch: throughput agregat (tok/s), decode per-request, TTFT, latency p50/max.
# Menyimpan CSV + JSON ke ~/llm-bench/ dengan timestamp + label.
import sys, json, time, threading, urllib.request, statistics, csv, os, datetime

URL = "http://127.0.0.1:11434/api/generate"
PROMPT = "Jelaskan proses fotosintesis secara ringkas dalam lima kalimat berbahasa Indonesia."

def one(model, num_predict, results, idx):
    body = json.dumps({"model": model, "prompt": PROMPT, "stream": True,
                       "options": {"num_predict": num_predict, "temperature": 0}}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; last = None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                if not line.strip():
                    continue
                if ttft is None:
                    ttft = time.time() - t0
                last = json.loads(line)
        t1 = time.time()
        ec = last.get("eval_count", 0); ed = last.get("eval_duration", 1) / 1e9
        results[idx] = {"ok": True, "ttft": ttft, "wall": t1 - t0, "eval_count": ec,
                        "eval_tps": ec / ed if ed > 0 else 0,
                        "prompt_eval_count": last.get("prompt_eval_count", 0),
                        "load": last.get("load_duration", 0) / 1e9}
    except Exception as e:
        results[idx] = {"ok": False, "err": str(e)[:120]}

def warm(model):
    one(model, 8, [None], 0)

def batch(model, conc, num_predict):
    results = [None] * conc
    threads = [threading.Thread(target=one, args=(model, num_predict, results, i)) for i in range(conc)]
    t0 = time.time()
    for th in threads: th.start()
    for th in threads: th.join()
    wall = time.time() - t0
    ok = [r for r in results if r and r.get("ok")]
    tot = sum(r["eval_count"] for r in ok)
    lat = [r["wall"] for r in ok]; ttfts = [r["ttft"] for r in ok if r["ttft"]]
    return {"model": model, "concurrency": conc, "num_predict": num_predict,
            "ok": len(ok), "fail": conc - len(ok), "wall_s": round(wall, 2),
            "agg_tok_s": round(tot / wall, 2) if wall > 0 else 0,
            "per_req_tok_s": round(statistics.mean([r["eval_tps"] for r in ok]), 2) if ok else 0,
            "ttft_s": round(statistics.mean(ttfts), 2) if ttfts else 0,
            "lat_p50_s": round(statistics.median(lat), 2) if lat else 0,
            "lat_max_s": round(max(lat), 2) if lat else 0}

def main():
    models = sys.argv[1].split(",")
    concs = [int(x) for x in sys.argv[2].split(",")]
    num_predict = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    label = sys.argv[5] if len(sys.argv) > 5 else "run"
    outdir = os.path.expanduser("~/llm-bench"); os.makedirs(outdir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = []
    print(f"# label={label} np={num_predict} reps={reps} stamp={stamp}", flush=True)
    for m in models:
        warm(m)
        for c in concs:
            for rep in range(reps):
                r = batch(m, c, num_predict); r["rep"] = rep; r["label"] = label
                rows.append(r)
                print(f"{m:18} c={c:<2} rep={rep} ok={r['ok']}/{c} wall={r['wall_s']:>6}s "
                      f"agg={r['agg_tok_s']:>6} tok/s per_req={r['per_req_tok_s']:>5} "
                      f"ttft={r['ttft_s']:>5}s p50={r['lat_p50_s']:>6}s max={r['lat_max_s']:>6}s", flush=True)
    csvp = f"{outdir}/bench-{label}-{stamp}.csv"
    with open(csvp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(f"{outdir}/bench-{label}-{stamp}.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("SAVED", csvp, flush=True)

if __name__ == "__main__":
    main()
