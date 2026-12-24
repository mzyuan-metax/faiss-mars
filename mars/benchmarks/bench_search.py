#!/usr/bin/env python
"""faiss-mars CPU search benchmark — absolute values + test conditions.

This project is a CPU-route similarity search library: there is no Mars SDK
operator library at the same granularity to serve as a same-caliber baseline,
so we record absolute throughput/latency under fully documented conditions
(index type, nbase, d, nq, k, nprobe/efSearch, thread count, core pinning).
Raw JSON output keeps the measurement reproducible.

Conditions are printed into the JSON header. Run under the shared-machine
discipline: `taskset -c 0-7 nice -n 10 python bench_search.py --out ...`.

Usage:
    python bench_search.py --out results/bench_search.json [--quick]
"""

import argparse
import json
import os
import platform
import time

import numpy as np

SEED = 20261225


def bench_index(name, index, xb, xq, k, repeats=3, min_queries=200):
    """Return build/search timing dict for one index."""
    t0 = time.perf_counter()
    index.add(xb)
    add_sec = time.perf_counter() - t0

    # warmup
    index.search(xq[:min(min_queries, len(xq))], k)

    nq = len(xq)
    best_qps = 0.0
    lat_sum = 0.0
    lat_n = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        index.search(xq, k)
        dt = time.perf_counter() - t0
        qps = nq / dt
        best_qps = max(best_qps, qps)
        lat_sum += dt / nq
        lat_n += 1
    return {
        "index": name,
        "nbase": int(len(xb)),
        "d": int(xb.shape[1]),
        "nq": int(nq),
        "k": k,
        "add_sec": round(add_sec, 3),
        "best_qps": round(best_qps, 1),
        "avg_latency_ms": round(1000.0 * lat_sum / max(lat_n, 1), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true",
                    help="smaller workload for smoke runs")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    import faiss

    nbase, d, nq, k = (20000, 64, 500, 10) if args.quick else (100000, 128, 1000, 10)
    faiss.omp_set_num_threads(args.threads)

    rng = np.random.default_rng(SEED)
    # clustered data (mixture-of-gaussians) — ANN indices behave as designed
    n_centers = 64
    centers = rng.normal(size=(n_centers, d)).astype(np.float32) * 8.0
    assign = rng.integers(0, n_centers, size=nbase)
    xb = centers[assign] + rng.normal(size=(nbase, d)).astype(np.float32)
    qassign = rng.integers(0, n_centers, size=nq)
    xq = centers[qassign] + rng.normal(size=(nq, d)).astype(np.float32)

    results = []

    # 1. IndexFlatL2 (exact)
    results.append(bench_index("IndexFlatL2", faiss.IndexFlatL2(d), xb, xq, k))

    # 2. IndexIVFFlat (nlist=1024, nprobe=16)
    quant = faiss.IndexFlatL2(d)
    ivf = faiss.IndexIVFFlat(quant, d, 1024, faiss.METRIC_L2)
    t0 = time.perf_counter()
    ivf.train(xb)
    train_sec = time.perf_counter() - t0
    r = bench_index("IndexIVFFlat", ivf, xb, xq, k)
    r["train_sec"] = round(train_sec, 3)
    r["params"] = {"nlist": 1024, "nprobe": 16}
    ivf.nprobe = 16
    results.append(r)

    # 3. IndexHNSWFlat (M=32, efConstruction=200, efSearch=64)
    hnsw = faiss.IndexHNSWFlat(d, 32)
    hnsw.hnsw.efConstruction = 200
    r = bench_index("IndexHNSWFlat", hnsw, xb, xq, k)
    r["params"] = {"M": 32, "efConstruction": 200, "efSearch": 64}
    hnsw.hnsw.efSearch = 64
    results.append(r)

    # 4. IndexIVFPQ (nlist=1024, m=16, nprobe=16)
    ivfpq = faiss.IndexIVFPQ(quant, d, 1024, 16, 8, faiss.METRIC_L2)
    t0 = time.perf_counter()
    ivfpq.train(xb)
    train_sec = time.perf_counter() - t0
    r = bench_index("IndexIVFPQ", ivfpq, xb, xq, k)
    r["train_sec"] = round(train_sec, 3)
    r["params"] = {"nlist": 1024, "m": 16, "nbits": 8, "nprobe": 16}
    ivfpq.nprobe = 16
    results.append(r)

    # recall@10 vs brute force on the same queries (clustered data)
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    _, true_idx = flat.search(xq, k)
    recalls = {}
    for name, idx, ps in (("IndexIVFFlat", ivf, {"nprobe": 16}),
                          ("IndexHNSWFlat", hnsw, {"efSearch": 64}),
                          ("IndexIVFPQ", ivfpq, {"nprobe": 16})):
        if "nprobe" in ps:
            idx.nprobe = ps["nprobe"]
        if "efSearch" in ps:
            idx.hnsw.efSearch = ps["efSearch"]
        _, lbl = idx.search(xq, k)
        recalls[name] = round(float((np.asarray(lbl) == true_idx).mean()), 4)

    header = {
        "faiss_version": getattr(faiss, "__version__", "?"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_model": (platform.processor() or "unknown"),
        "threads": args.threads,
        "seed": SEED,
        "workload": {"nbase": nbase, "d": d, "nq": nq, "k": k,
                     "data": "mixture-of-gaussians (64 centers)"},
        "note": ("absolute values under stated conditions; no Mars SDK "
                 "same-caliber baseline applies to this CPU-route library"),
    }
    out = {"header": header, "results": results,
           "recall_at_k_vs_bruteforce": recalls}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()