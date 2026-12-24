#!/usr/bin/env python
"""dd runtime SIMD dispatch verification for faiss-mars (CPU route).

faiss-mars builds libfaiss with FAISS_OPT_LEVEL=dd: every SIMD tier
(generic / AVX2 / AVX512 / AVX512_VPOPCNT / AVX512_SPR) is compiled into the
single libfaiss.so and the tier is selected at runtime from CPU capabilities
(via the SIMDConfig API exposed through the SWIG bindings). The only in-tree
build adaptation strips the `-mavx512fp16` compiler capability probe for GCC
< 12 (the SPR SQ kernel uses VNNI+BF16 intrinsics only — no FP16 intrinsics —
so semantics are unchanged; see AGENTS.md §5.1).

This test verifies the dispatch behavior on the host:

  1. the build really is a dynamic-dispatch build (has_dynamic_dispatch);
  2. the runtime-selected level is consistent with the host CPU features
     read from /proc/cpuinfo (level >= AVX2 when avx2 present, >= AVX512
     when avx512f present);
  3. get_dispatched_level() == get_level() (dispatch mechanism agrees with
     the configured level);
  4. the supported-levels bitmask contains the x86 tiers compiled in;
  5. fallback works: pinning the level to AVX2 still yields exact search
     results vs numpy brute force, and the previous level is restored;
  6. setting an unsupported level (ARM_NEON on x86) raises FaissException;
  7. the dd build loads the single generic SWIG module (`faiss.swigfaiss`)
     — per-ISA wrapper modules are not built (dispatch happens inside C++).

Usage (inside a venv with the faiss-mars wheel installed):
    python test_dd_dispatch.py [--json out.json]
Exit code: 0 = all checks pass, 1 = any check fails.
"""

import argparse
import json
import os
import platform
import sys

import numpy as np

SEED = 20261225
N_BASE = 4096
N_QUERY = 128
D = 64
K = 8

# SIMDLevel enum ordinals (faiss/utils/simd_levels.h, upstream-stable values)
LEVEL_ORD = {
    "NONE": 0, "AVX2": 1, "AVX512": 2, "AVX512_SPR": 3,
    "ARM_NEON": 4, "ARM_SVE": 5, "RISCV_RVV": 6, "AVX512_VPOPCNT": 7,
}


def cpu_flags():
    """Read x86 CPU feature flags from /proc/cpuinfo (Linux only)."""
    flags = set()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("flags"):
                    flags |= set(line.split(":", 1)[1].split())
                    break
    except OSError:
        pass
    return flags


def brute_topk_l2(base, query, k):
    # (N_QUERY, N_BASE) — exact L2 top-k via full expansion
    d = ((query[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    rows = np.arange(query.shape[0])[:, None]
    order = np.argsort(d[rows, idx], axis=1)
    return idx[rows, order], d[rows, idx][rows, order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import faiss

    res = {"faiss_version": getattr(faiss, "__version__", "?"),
           "python": sys.version.split()[0],
           "machine": platform.machine(), "checks": {}}
    overall = True

    cfg = faiss.SIMDConfig

    # --- 1. dynamic-dispatch build -------------------------------------
    dd = bool(cfg.has_dynamic_dispatch())
    res["checks"]["has_dynamic_dispatch"] = {"value": dd, "pass": dd}
    overall &= dd

    # --- 2. runtime level consistent with CPU features ------------------
    level_name = cfg.get_level_name()
    level_ord = int(cfg.get_level())
    flags = cpu_flags() if platform.machine() == "x86_64" else set()
    min_ord = 0
    if "avx2" in flags:
        min_ord = max(min_ord, LEVEL_ORD["AVX2"])
    if "avx512f" in flags:
        min_ord = max(min_ord, LEVEL_ORD["AVX512"])
    level_ok = level_ord >= min_ord and level_name in LEVEL_ORD
    res["checks"]["level_vs_cpuinfo"] = {
        "level": level_name, "level_ord": level_ord,
        "min_ord_required_by_cpuinfo": min_ord,
        "cpu_avx2": "avx2" in flags, "cpu_avx512f": "avx512f" in flags,
        "pass": level_ok}
    overall &= level_ok

    # --- 3. dispatched level == configured level -------------------------
    dispatched = int(cfg.get_dispatched_level())
    disp_ok = dispatched == level_ord
    res["checks"]["dispatched_eq_level"] = {
        "get_level": level_name, "get_dispatched_level_ord": dispatched,
        "pass": disp_ok}
    overall &= disp_ok

    # --- 4. compiled-in tiers present (dd build compiles all x86 tiers) ---
    tiers = {}
    if platform.machine() == "x86_64":
        for tier in ("AVX2", "AVX512", "AVX512_VPOPCNT", "AVX512_SPR"):
            tiers[tier] = bool(cfg.is_simd_level_available(
                getattr(faiss, f"SIMDLevel_{tier}")))
    tiers_ok = all(tiers.values()) if tiers else True
    res["checks"]["compiled_tiers"] = {"tiers": tiers, "pass": tiers_ok}
    overall &= tiers_ok

    # --- 5. AVX2 fallback still exact; level restored ---------------------
    if platform.machine() == "x86_64" and tiers.get("AVX2", False):
        rng = np.random.default_rng(SEED)
        base = rng.normal(size=(N_BASE, D)).astype(np.float32)
        query = rng.normal(size=(N_QUERY, D)).astype(np.float32)
        idx = faiss.IndexFlatL2(D)
        idx.add(base)
        tl, td = brute_topk_l2(base, query, K)

        fallback_ok = True
        detail = {}
        try:
            cfg.set_level(faiss.SIMDLevel_AVX2)
            after = cfg.get_level_name()
            dts, lbl = idx.search(query, K)
            exact = bool((np.asarray(lbl) == tl).all())
            rel = float(np.max(np.abs(np.asarray(dts) - td)
                                / np.maximum(np.abs(td), 1e-9)))
            fallback_ok = (after == "AVX2") and exact and rel < 1e-5
            detail = {"pinned_level": after, "labels_exact": exact,
                      "max_rel_dist_err": rel}
        finally:
            cfg.set_level(faiss.to_simd_level(level_name))  # restore
        restored = cfg.get_level_name() == level_name
        fallback_ok &= restored
        detail["restored_level"] = cfg.get_level_name()
        res["checks"]["avx2_fallback_exact"] = {"pass": fallback_ok, **detail}
        overall &= fallback_ok
    else:
        res["checks"]["avx2_fallback_exact"] = {
            "pass": True, "skipped": "non-x86_64 or AVX2 tier not compiled in"}

    # --- 6. unsupported level raises --------------------------------------
    if platform.machine() == "x86_64" and not bool(
            cfg.is_simd_level_available(faiss.SIMDLevel_ARM_NEON)):
        raised = False
        try:
            cfg.set_level(faiss.SIMDLevel_ARM_NEON)
        except Exception:
            raised = True
        res["checks"]["unsupported_level_raises"] = {"pass": raised}
        overall &= raised
    else:
        res["checks"]["unsupported_level_raises"] = {
            "pass": True, "skipped": "ARM_NEON available or non-x86_64"}

    # --- 7. dd build loads the single generic SWIG module -----------------
    generic_mod = "faiss.swigfaiss" in sys.modules
    res["checks"]["generic_swig_module"] = {
        "faiss.swigfaiss_loaded": generic_mod, "pass": generic_mod}
    overall &= generic_mod

    results = {"machine": platform.machine(), "overall_pass": bool(overall),
               **res}
    print(json.dumps(results, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
    print("\n=== summary ===")
    for name, c in res["checks"].items():
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {name}")
    print(f"  OVERALL: {'PASS' if overall else 'FAIL'}")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()