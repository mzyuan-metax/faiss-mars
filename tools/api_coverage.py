#!/usr/bin/env python
"""API / index coverage measurement for faiss-mars.

Subcommands:
  dump            runtime introspection of the installed `faiss` package
                  (run inside the venv under test) -> surface JSON
  extract-swigpy  static extraction of the public surface from a generated
                  swigfaiss.py (e.g. extracted from an upstream faiss-gpu
                  wheel = full upstream surface, CPU+GPU) -> surface JSON
  diff            compare two surface JSONs (mars vs reference) ->
                  api_coverage.csv + api_coverage.json (support rate %)
  indexes         index-type coverage table from surface JSONs + the static
                  C++ header inventory of the source tree -> index_coverage.csv

The support rate = |names present in BOTH| / |names in the reference surface|.
"""

import argparse
import ast
import csv
import glob
import json
import os
import sys

SWIG_INTERNALS = {"this", "thisown", "swig_getattr", "swig_setattr",
                  "swig_destroy", "acquire", "release"}


# ---------------------------------------------------------------- dump (runtime)
def dump_runtime():
    import faiss

    surface = {"source": "runtime-introspection", "module": "faiss",
               "version": getattr(faiss, "__version__", "?"), "names": {}}

    def add(name, kind, members=None):
        surface["names"][name] = {"kind": kind, "members": members or []}

    for name in dir(faiss):
        if name.startswith("_"):
            continue
        obj = getattr(faiss, name)
        if isinstance(obj, type):
            members = sorted(
                m for m in dir(obj)
                if not m.startswith("_") and m not in SWIG_INTERNALS
            )
            add(name, "class", members)
        elif callable(obj):
            add(name, "function")
        else:
            add(name, "other")

    # contrib subpackages (optional deps handled gracefully)
    for sub in ("contrib", "contrib.torch", "contrib.e_means",
                "contrib.optimal_kmeans", "contrib.vector_transform"):
        try:
            mod = __import__(f"faiss.{sub}", fromlist=["*"])
        except Exception as e:  # noqa: BLE001
            surface["names"][f"faiss.{sub}"] = {
                "kind": "module", "members": [], "import_error": str(e)}
            continue
        members = sorted(m for m in dir(mod) if not m.startswith("_"))
        surface["names"][f"faiss.{sub}"] = {"kind": "module", "members": members}

    return surface


# ------------------------------------------------------- extract-swigpy (static)
def extract_swigpy(path):
    """Parse a SWIG-generated swigfaiss*.py and extract the public surface."""
    with open(path) as f:
        tree = ast.parse(f.read())

    surface = {"source": f"swigpy:{os.path.basename(path)}",
               "module": "faiss", "version": "?", "names": {}}

    def members_of_class(node):
        members = []
        for b in node.body:
            if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not b.name.startswith("_"):
                    members.append(b.name)
            elif isinstance(b, ast.Assign):
                for t in b.targets:
                    if isinstance(t, ast.Name) and not t.id.startswith("_"):
                        members.append(t.id)
        return sorted(set(members) - SWIG_INTERNALS)

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            surface["names"][node.name] = {
                "kind": "class", "members": members_of_class(node)}
        elif isinstance(node, ast.FunctionDef):
            if not node.name.startswith("_"):
                surface["names"][node.name] = {"kind": "function", "members": []}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # module-level imports of helper names (e.g. from .swigfaiss import *)
            pass
    # SWIG proxies export every wrapped symbol at module level via the
    # `from . import _swigfaiss` + __all__-less re-export pattern; the class
    # defs above are the authoritative class list. Module-level wrapped
    # functions also appear as `def name(...)` wrappers — captured above.
    return surface


# ------------------------------------------------------------------------- diff
def load_surface(p):
    with open(p) as f:
        return json.load(f)


def diff_surfaces(mars, ref):
    m_names = set(mars["names"])
    r_names = set(ref["names"])
    both = m_names & r_names
    only_mars = m_names - r_names
    only_ref = r_names - m_names

    support = len(both) / len(r_names) * 100 if r_names else 0.0

    rows = []
    for name in sorted(r_names | m_names):
        in_m, in_r = name in m_names, name in r_names
        if in_m and in_r:
            status = "match"
        elif in_r and not in_m:
            status = "missing_in_mars"
        else:
            status = "extra_in_mars"
        kind = (ref["names"].get(name) or mars["names"].get(name) or {}).get("kind", "?")
        rows.append({"name": name, "kind": kind, "in_mars": in_m,
                     "in_reference": in_r, "status": status})

    # member-level comparison for matched classes (informational)
    member_mismatch = {}
    for name in sorted(both):
        mm = mars["names"][name].get("members") or []
        rm = ref["names"][name].get("members") or []
        if mm and rm and (set(mm) != set(rm)):
            member_mismatch[name] = {
                "only_in_mars": sorted(set(mm) - set(rm)),
                "only_in_reference": sorted(set(rm) - set(mm)),
            }

    summary = {
        "reference_surface": ref.get("source"),
        "mars_surface": mars.get("source"),
        "reference_total": len(r_names),
        "mars_total": len(m_names),
        "matched": len(both),
        "missing_in_mars": sorted(only_ref),
        "extra_in_mars": sorted(only_mars),
        "api_support_rate_pct": round(support, 2),
        "member_level_mismatch_classes": len(member_mismatch),
    }
    return rows, summary, member_mismatch


# --------------------------------------------------------------------- indexes
INDEX_FAMILIES = [
    ("Binary", ("IndexBinary",)),
    ("HNSW", ("IndexHNSW",)),
    ("IVF", ("IndexIVF",)),
    ("PQ", ("IndexPQ",)),
    ("SQ", ("IndexScalarQuantizer",)),
    ("Flat", ("IndexFlat",)),
    ("RaBitQ", ("IndexRaBitQ",)),
    ("NSG", ("IndexNSG",)),
    ("SVS", ("IndexSVS",)),
    ("GPU", ("GpuIndex", "Gpu",)),
]


def family_of(name):
    for fam, prefixes in INDEX_FAMILIES:
        if any(name.startswith(p) or p in name for p in prefixes):
            return fam
    if name.startswith("Index"):
        return "Other"
    return "-"


def index_table(args):
    surfaces = {}
    for label, path in (("mars", args.mars), ("official_cpu", args.official),
                        ("upstream_full", args.upstream_full)):
        if path and os.path.exists(path):
            surfaces[label] = load_surface(path)
        else:
            surfaces[label] = None

    # static C++ inventory: faiss/Index*.h (+ Index2Layer etc.)
    cpp = set()
    if args.cpp_dir:
        for h in glob.glob(os.path.join(args.cpp_dir, "Index*.h")):
            base = os.path.basename(h)[:-2]
            cpp.add(base)

    def visible(label, name):
        s = surfaces.get(label)
        return bool(s) and name in s["names"]

    rows = []
    all_names = set(cpp)
    for s in surfaces.values():
        if s:
            all_names |= {n for n in s["names"] if n.startswith(("Index", "Gpu"))}
    for name in sorted(all_names):
        fam = family_of(name)
        if fam == "-":
            continue
        row = {
            "index_class": name,
            "family": fam,
            "in_cpp_headers": name in cpp,
            "cpu_built_mars": visible("mars", name),
            "in_official_cpu_wheel": visible("official_cpu", name),
            "in_upstream_full_surface": visible("upstream_full", name),
        }
        if row["cpu_built_mars"]:
            row["status"] = "supported"
        elif row["in_upstream_full_surface"]:
            row["status"] = "not_built_gpu_or_excluded"
        else:
            row["status"] = "internal_or_unbound"
        rows.append(row)

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    supported = sum(1 for r in rows if r["status"] == "supported")
    print(json.dumps({
        "index_classes_total": len(rows),
        "supported_in_mars": supported,
        "csv": args.csv,
    }, indent=2))


def extract_gpu_static(swig_path, faiss_dir):
    """Statically extract the GPU Python surface: %include'd faiss/gpu headers
    from swigfaiss.swig's GPU_WRAPPER blocks -> top-level struct/class names.

    Used for the "upstream full surface (CPU+GPU)" denominator when the
    faiss-gpu wheel is not available for runtime introspection. cuVS-only
    headers (GpuIndexCagra/GpuIndexBinaryCagra) are excluded (standard
    faiss-gpu build surface); reported separately in the summary.
    """
    import re

    with open(swig_path) as f:
        swig_text = f.read()
    headers = re.findall(r"%include\s+<(faiss/gpu/[^>]+)\.h>", swig_text)
    headers = sorted(set(headers))
    cuvs_only = {"faiss/gpu/GpuIndexCagra", "faiss/gpu/GpuIndexBinaryCagra"}

    surface = {"source": "static-gpu-header-extraction", "module": "faiss",
               "version": "?", "names": {}}
    cuvs_names = []
    for h in headers:
        # h = "faiss/gpu/GpuIndex" (extension stripped by the regex);
        # faiss_dir = ".../faiss"
        rel = h[len("faiss/"):]  # "gpu/GpuIndex"
        path = os.path.join(faiss_dir, rel + ".h")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            text = f.read()
        for m in re.finditer(r"^(?:struct|class)\s+(\w+)", text, re.M):
            name = m.group(1)
            if name.startswith("_"):
                continue
            entry = {"kind": "class", "members": [], "gpu": True}
            if h in cuvs_only:
                cuvs_names.append(name)
            else:
                surface["names"][name] = entry
    surface["cuvs_only_names"] = cuvs_names
    return surface


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dump")
    p.add_argument("--out", required=True)

    p = sub.add_parser("extract-swigpy")
    p.add_argument("--swigpy", required=True, help="path to generated swigfaiss.py")
    p.add_argument("--out", required=True)

    p = sub.add_parser("diff")
    p.add_argument("--mars", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--json", required=True)

    p = sub.add_parser("indexes")
    p.add_argument("--mars")
    p.add_argument("--official")
    p.add_argument("--upstream-full")
    p.add_argument("--cpp-dir")
    p.add_argument("--csv", required=True)

    p = sub.add_parser("extract-gpu-static")
    p.add_argument("--swig", required=True, help="path to swigfaiss.swig")
    p.add_argument("--faiss-dir", required=True, help="path to faiss/ source dir")
    p.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "dump":
        s = dump_runtime()
        with open(args.out, "w") as f:
            json.dump(s, f, indent=2)
        print(f"dumped {len(s['names'])} names -> {args.out}")
    elif args.cmd == "extract-gpu-static":
        s = extract_gpu_static(args.swig, args.faiss_dir)
        with open(args.out, "w") as f:
            json.dump(s, f, indent=2)
        print(f"extracted {len(s['names'])} GPU names "
              f"(+{len(s.get('cuvs_only_names', []))} cuVS-only) -> {args.out}")
    elif args.cmd == "extract-swigpy":
        s = extract_swigpy(args.swigpy)
        with open(args.out, "w") as f:
            json.dump(s, f, indent=2)
        print(f"extracted {len(s['names'])} names -> {args.out}")
    elif args.cmd == "diff":
        mars, ref = load_surface(args.mars), load_surface(args.ref)
        rows, summary, mm = diff_surfaces(mars, ref)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "member_mismatches": mm}, f, indent=2)
        print(json.dumps(summary, indent=2))
    elif args.cmd == "indexes":
        index_table(args)


if __name__ == "__main__":
    main()
