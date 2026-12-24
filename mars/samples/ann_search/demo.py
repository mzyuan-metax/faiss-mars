#!/usr/bin/env python
"""faiss-mars ANN search demo: exact vs IVF vs HNSW on clustered data.

Builds a synthetic mixture-of-gaussians dataset, indexes it with three
index types (IndexFlatL2 exact / IndexIVFFlat / IndexHNSWFlat), runs the
same query batch, and reports recall@10 against the exact ground truth
plus search latency. Writes results.json next to this script.

Run:  python demo.py            (inside a venv with the faiss-mars wheel)
"""

import json
import os
import time

import numpy as np
import faiss

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261225
NBASE, D, NQ, K = 50000, 128, 1000, 10


def main():
    faiss.omp_set_num_threads(8)
    rng = np.random.default_rng(SEED)

    # clustered data — ANN indices behave as designed on this distribution
    centers = rng.normal(size=(64, D)).astype(np.float32) * 8.0
    xb = centers[rng.integers(0, 64, NBASE)] \
        + rng.normal(size=(NBASE, D)).astype(np.float32)
    xq = centers[rng.integers(0, 64, NQ)] \
        + rng.normal(size=(NQ, D)).astype(np.float32)

    out = {"faiss_version": getattr(faiss, "__version__", "?"),
           "workload": {"nbase": NBASE, "d": D, "nq": NQ, "k": K},
           "indices": {}}

    # exact ground truth
    exact = faiss.IndexFlatL2(D)
    exact.add(xb)
    t0 = time.perf_counter()
    _, true_lbl = exact.search(xq, K)
    out["indices"]["IndexFlatL2"] = {
        "type": "exact",
        "search_sec": round(time.perf_counter() - t0, 4),
        "qps": round(NQ / max(time.perf_counter() - t0, 1e-9), 1),
    }

    # IVF
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatL2(D), D, 256, faiss.METRIC_L2)
    ivf.train(xb)
    ivf.add(xb)
    ivf.nprobe = 16
    t0 = time.perf_counter()
    _, lbl = ivf.search(xq, K)
    dt = time.perf_counter() - t0
    out["indices"]["IndexIVFFlat"] = {
        "type": "approx (nlist=256, nprobe=16)",
        "search_sec": round(dt, 4),
        "qps": round(NQ / dt, 1),
        "recall_at_10": round(float((lbl == true_lbl).mean()), 4),
    }

    # HNSW
    hnsw = faiss.IndexHNSWFlat(D, 32)
    hnsw.hnsw.efConstruction = 200
    hnsw.add(xb)
    hnsw.hnsw.efSearch = 64
    t0 = time.perf_counter()
    _, lbl = hnsw.search(xq, K)
    dt = time.perf_counter() - t0
    out["indices"]["IndexHNSWFlat"] = {
        "type": "approx (M=32, efConstruction=200, efSearch=64)",
        "search_sec": round(dt, 4),
        "qps": round(NQ / dt, 1),
        "recall_at_10": round(float((lbl == true_lbl).mean()), 4),
    }

    path = os.path.join(HERE, "results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()