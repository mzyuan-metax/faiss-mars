#!/usr/bin/env python
"""Reference-oracle protocol: faiss-mars vs official faiss-cpu wheel.

The official upstream wheel (faiss-cpu, same upstream version) is installed in
a separate reference venv. Both builds implement identical CPU semantics, so
search results over identical data/indexes must agree (labels exactly,
distances within tight tolerance — only BLAS/SIMD accumulation order may
differ).

Roles (run with the respective venv's python):
  gen        generate the shared dataset (fixed seed)      [either venv]
  build      build+train indexes, search, save results     [mars venv]
             also writes the trained index files
  search     load index files, search, save results        [oracle venv]
  compare    diff build vs search results                  [either venv]

Artifacts live under --workdir (default /tmp/faiss-oracle):
  data.npz            shared dataset
  flat.index           IndexFlatL2
  ivfflat.index        trained IndexIVFFlat
  hnsw.index           IndexHNSW
  mars_results.json    search results from the mars build
  oracle_results.json  search results from the official wheel
"""

import argparse
import json
import os
import sys

import numpy as np

SEED = 4321
N_BASE = 20000
N_QUERY = 1000
D = 64
K = 10
NLIST = 100


def make_data(workdir):
    path = os.path.join(workdir, "data.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["base"], z["query"]
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=(N_BASE, D)).astype(np.float32)
    query = rng.normal(size=(N_QUERY, D)).astype(np.float32)
    np.savez(path, base=base, query=query)
    return base, query


def do_build(workdir):
    import faiss
    base, query = make_data(workdir)

    flat = faiss.IndexFlatL2(D)
    flat.add(base)

    quant = faiss.IndexFlatL2(D)
    ivf = faiss.IndexIVFFlat(quant, D, NLIST, faiss.METRIC_L2)
    ivf.train(base)
    ivf.add(base)
    ivf.nprobe = 16

    hnsw = faiss.IndexHNSWFlat(D, 16)  # IndexHNSW is abstract; HNSWFlat concrete
    hnsw.hnsw.efConstruction = 200
    hnsw.add(base)
    hnsw.hnsw.efSearch = 64

    quant_pq = faiss.IndexFlatL2(D)
    ivfpq = faiss.IndexIVFPQ(quant_pq, D, NLIST, 8, 8, faiss.METRIC_L2)
    ivfpq.train(base)
    ivfpq.add(base)
    ivfpq.nprobe = 16

    for name, idx in (("flat", flat), ("ivfflat", ivf), ("hnsw", hnsw),
                      ("ivfpq", ivfpq)):
        faiss.write_index(idx, os.path.join(workdir, f"{name}.index"))

    out = {}
    for name in ("flat", "ivfflat", "hnsw", "ivfpq"):
        idx = faiss.read_index(os.path.join(workdir, f"{name}.index"))
        # search-time params are not serialized; set them identically on both
        # sides so the comparison is apples-to-apples
        if name == "ivfflat":
            idx.nprobe = 16
        elif name == "hnsw":
            idx.hnsw.efSearch = 64
        elif name == "ivfpq":
            idx.nprobe = 16
        dts, lbl = idx.search(query, K)
        out[name] = {"labels": lbl.tolist(), "distances": dts.tolist()}
    with open(os.path.join(workdir, "mars_results.json"), "w") as f:
        json.dump({"faiss_version": getattr(faiss, "__version__", "?"),
                   "results": out}, f)
    print(f"build: wrote indexes + mars_results.json (faiss {getattr(faiss, '__version__', '?')})")


def do_search(workdir):
    import faiss
    _, query = make_data(workdir)
    out = {}
    for name in ("flat", "ivfflat", "hnsw", "ivfpq"):
        idx = faiss.read_index(os.path.join(workdir, f"{name}.index"))
        # search-time params are not serialized; set them identically to the
        # build side so both search under identical conditions
        if name == "ivfflat":
            idx.nprobe = 16
        elif name == "hnsw":
            idx.hnsw.efSearch = 64
        elif name == "ivfpq":
            idx.nprobe = 16
        dts, lbl = idx.search(query, K)
        out[name] = {"labels": lbl.tolist(), "distances": dts.tolist()}
    with open(os.path.join(workdir, "oracle_results.json"), "w") as f:
        json.dump({"faiss_version": getattr(faiss, "__version__", "?"),
                   "results": out}, f)
    print(f"search: wrote oracle_results.json (faiss {getattr(faiss, '__version__', '?')})")


def do_compare(workdir):
    with open(os.path.join(workdir, "mars_results.json")) as f:
        mars = json.load(f)
    with open(os.path.join(workdir, "oracle_results.json")) as f:
        oracle = json.load(f)

    report = {"mars_version": mars.get("faiss_version"),
              "oracle_version": oracle.get("faiss_version"),
              "indexes": {}}
    overall = True
    for name in ("flat", "ivfflat", "hnsw", "ivfpq"):
        m, o = mars["results"][name], oracle["results"][name]
        ml = np.asarray(m["labels"], dtype=np.int64)
        ol = np.asarray(o["labels"], dtype=np.int64)
        md = np.asarray(m["distances"], dtype=np.float64)
        od = np.asarray(o["distances"], dtype=np.float64)
        labels_exact = bool((ml == ol).all())
        match_frac = float((ml == ol).mean())
        denom = np.maximum(np.abs(od), 1e-9)
        max_rel = float(np.max(np.abs(md - od) / denom))
        ok = labels_exact and max_rel < 1e-4
        overall &= ok
        report["indexes"][name] = {
            "labels_exact_match": labels_exact,
            "label_match_fraction": match_frac,
            "max_rel_distance_err": max_rel,
            "pass": ok,
        }
    report["overall_pass"] = bool(overall)
    print(json.dumps(report, indent=2))
    sys.exit(0 if overall else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["gen", "build", "search", "compare"])
    ap.add_argument("--workdir", default="/tmp/faiss-oracle")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    if args.role == "gen":
        make_data(args.workdir)
        print("gen: data ready")
    elif args.role == "build":
        do_build(args.workdir)
    elif args.role == "search":
        do_search(args.workdir)
    elif args.role == "compare":
        do_compare(args.workdir)


if __name__ == "__main__":
    main()
