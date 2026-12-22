#!/usr/bin/env python
"""Diagnostic probe: IP sign convention, IVF nprobe, HNSW efSearch, binary ties."""
import numpy as np
import faiss

rng = np.random.default_rng(7)

print("=== 1. IndexFlatIP sign probe ===")
xb = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=np.float32)
xq = np.array([[1, 0]], dtype=np.float32)
idx = faiss.IndexFlatIP(2)
idx.add(xb)
D, I = idx.search(xq, 4)
print("vectors:", xb.tolist(), "query:", xq.tolist())
print("faiss D:", D.tolist(), "I:", I.tolist())
print("true dots:", [float(xq[0] @ v) for v in xb])
print("=> faiss returns", "NEGATED dots (-dot)" if D[0][0] < 0 else "RAW dots (+dot)")

print("\n=== 2. IVFFlat nprobe behavior ===")
N, d, nlist = 5000, 32, 50
base = rng.normal(size=(N, d)).astype(np.float32)
query = rng.normal(size=(100, d)).astype(np.float32)
quant = faiss.IndexFlatL2(d)
ivf = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_L2)
ivf.train(base)
ivf.add(base)
print("ivf.ntotal:", ivf.ntotal, "nlist:", ivf.nlist)
print("default nprobe:", ivf.nprobe)
ivf.nprobe = 16
print("after set ivf.nprobe:", ivf.nprobe)

# exact reference
flat = faiss.IndexFlatL2(d)
flat.add(base)
Df, If = flat.search(query, 10)

# full scan (nprobe = nlist) must equal exact
ivf.nprobe = nlist
Dfull, Ifull = ivf.search(query, 10)
print("full-scan labels == exact labels:", bool((Ifull == If).all()))
print("full-scan max dist diff:", float(np.max(np.abs(Dfull - Df))))

# nprobe=16 recall vs exact
ivf.nprobe = 16
D16, I16 = ivf.search(query, 10)
hit = sum(set(t.tolist()).issubset(set(g.tolist())) for g, t in zip(I16, If))
print(f"nprobe=16 recall@10 vs exact: {hit/len(query):.3f}")

# SearchParameters route (bypass attribute)
sp = faiss.SearchParametersIVF()
sp.nprobe = 16
params = faiss.SearchParameters()
params.sp = sp  # may not exist; guard
try:
    Dp, Ip = ivf.search(query, 10, params)
    print("params-route search OK")
except Exception as e:
    print("params-route:", type(e).__name__, str(e)[:80])

print("\n=== 3. HNSW efSearch behavior ===")
hnsw = faiss.IndexHNSWFlat(d, 16)
hnsw.hnsw.efConstruction = 100
hnsw.add(base)
print("default efSearch:", hnsw.hnsw.efSearch)
hnsw.hnsw.efSearch = 64
print("after set efSearch:", hnsw.hnsw.efSearch)
Dh, Ih = hnsw.search(query, 10)
hit = sum(set(t.tolist()).issubset(set(g.tolist())) for g, t in zip(Ih, If))
print(f"efSearch=64 recall@10: {hit/len(query):.3f}")
hnsw.hnsw.efSearch = 400
Dh2, Ih2 = hnsw.search(query, 10)
hit2 = sum(set(t.tolist()).issubset(set(g.tolist())) for g, t in zip(Ih2, If))
print(f"efSearch=400 recall@10: {hit2/len(query):.3f}")

print("\n=== 4. Binary tie analysis ===")
D_bin = 64
bb_base = rng.integers(0, 2, size=(2000, D_bin)).astype(np.uint8)
bb_query = rng.integers(0, 2, size=(100, D_bin)).astype(np.uint8)
bp_base = np.packbits(bb_base, axis=1)
bp_query = np.packbits(bb_query, axis=1)
bidx = faiss.IndexBinaryFlat(D_bin)
bidx.add(bp_base)
Db, Ib = bidx.search(bp_query, 10)
# ground truth hamming
xor = (bb_query[:, None, :] != bb_base[None, :, :]).sum(-1)
idx_t = np.argpartition(xor, 9, axis=1)[:, :10]
rows = np.arange(100)[:, None]
od = xor[rows, idx_t]
order = np.argsort(od, axis=1)
tl = idx_t[rows, order]
td = od[rows, order]
lab_match = bool((Ib == tl).all())
dist_sorted_match = bool(np.array_equal(np.sort(Db, axis=1), np.sort(td.astype(np.float32), axis=1)))
# tie count at boundary
ties = int(sum(1 for i in range(100) if np.sum(xor[i] == xor[i].min()) > 10))
print(f"labels match: {lab_match}, sorted-dist match: {dist_sorted_match}, queries with >10 tied-min: {ties}")