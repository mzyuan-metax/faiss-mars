#!/usr/bin/env bash
# run_all.sh — faiss-mars functional test one-click runner (mars/tests/).
#
# Coverage categories exercised (this project = CPU-route similarity search
# library; see mars/reports/ for the four-state lists):
#   1. env probe          — venv/python/numpy/faiss import + version
#   2. dd dispatch        — runtime SIMD dispatch (test_dd_dispatch.py)
#   3. Track A            — absolute verification (tools/verify_recall.py,
#                           12 gated checks incl. recall + zero-HCR stderr)
#   4. Track B oracle     — vs official faiss-cpu reference wheel
#                           (tools/oracle_protocol.py; CONDITIONAL: needs the
#                           reference venv — skipped with a note otherwise)
#   5. API surface        — runtime introspection diff vs the committed
#                           official reference surface (coverage/surface_official.json)
#   6. index surface      — index family coverage recompute (108/108 check)
#
# Usage:
#   bash mars/tests/run_all.sh
# Environment overrides:
#   FAISS_TEST_VENV  venv with the faiss-mars wheel   (default $HOME/venv-faiss-test)
#   FAISS_REF_VENV   venv with the official faiss-cpu (default $HOME/venv-faiss-ref)
#   FAISS_KEEP_WORK  keep oracle workdir (default /tmp/faiss-oracle-runall)
# Shared-machine discipline: run under `taskset -c 0-7 nice -n 10` (CPU route,
# no GPU needed — FAISS_ENABLE_GPU=OFF build).
#
# Exit code: 0 = all executed steps PASS (skipped steps noted), 1 = any FAIL.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# --- relative-path self-check (runner must live at <repo>/mars/tests) -----
if [ ! -f "$REPO/build_mars.sh" ] || [ ! -d "$REPO/faiss" ]; then
    echo "FATAL: runner self-check failed — $REPO does not look like the" \
         "faiss-mars repo root (expected build_mars.sh + faiss/)." >&2
    exit 2
fi

VENV="${FAISS_TEST_VENV:-$HOME/venv-faiss-test}"
REF_VENV="${FAISS_REF_VENV:-$HOME/venv-faiss-ref}"
WORK="${FAISS_KEEP_WORK:-/tmp/faiss-oracle-runall}"
RES="$HERE/results"
mkdir -p "$RES"

PASS=0; FAIL=0; SKIP=0
step() { # step <name> <cmd...>
    local name="$1"; shift
    echo; echo "===== STEP: $name ====="
    if "$@" > "$RES/$name.log" 2>&1; then
        echo "[PASS] $name"; PASS=$((PASS+1))
    else
        local rc=$?
        echo "[FAIL] $name (rc=$rc) — see $RES/$name.log"; FAIL=$((FAIL+1))
        tail -5 "$RES/$name.log" | sed 's/^/    | /'
    fi
}
skip() { echo "[SKIP] $1 — $2"; SKIP=$((SKIP+1)); }

# --- venv resolution -------------------------------------------------------
PY=""
if [ -x "$VENV/bin/python" ]; then
    PY="$VENV/bin/python"
elif command -v python3 >/dev/null && python3 -c "import faiss" 2>/dev/null; then
    PY="$(command -v python3)"
    echo "NOTE: $VENV not found; using system python3 with faiss importable."
else
    echo "FATAL: no venv with faiss-mars installed (tried $VENV). Set FAISS_TEST_VENV." >&2
    exit 2
fi
echo "repo:    $REPO"
echo "venv:    $PY"
echo "ref:     $REF_VENV"
echo "results: $RES"

# --- 1. env probe ------------------------------------------------------------
step env_probe "$PY" - <<'EOF'
import sys, numpy, faiss
print("python :", sys.version.split()[0])
print("numpy  :", numpy.__version__)
print("faiss  :", faiss.__version__, "@", faiss.__file__)
EOF

# --- 2. dd runtime SIMD dispatch ---------------------------------------------
step dd_dispatch "$PY" "$HERE/test_dd_dispatch.py" --json "$RES/dd_dispatch.json"

# --- 3. Track A: absolute verification ----------------------------------------
step track_a "$PY" "$REPO/tools/verify_recall.py" --json "$RES/verify_recall.json"

# --- 4. Track B: official oracle (CONDITIONAL on reference venv) ---------------
if [ -x "$REF_VENV/bin/python" ] && \
   "$REF_VENV/bin/python" -c "import faiss" 2>/dev/null; then
    rm -rf "$WORK"; mkdir -p "$WORK"
    step oracle_gen   "$PY"    "$REPO/tools/oracle_protocol.py" gen    --workdir "$WORK"
    step oracle_build "$PY"    "$REPO/tools/oracle_protocol.py" build  --workdir "$WORK"
    step oracle_search "$REF_VENV/bin/python" "$REPO/tools/oracle_protocol.py" search --workdir "$WORK"
    step oracle_compare "$PY"  "$REPO/tools/oracle_protocol.py" compare --workdir "$WORK"
    # compare prints the JSON report to stdout → captured in the step log
    cp "$RES/oracle_compare.log" "$RES/oracle_compare.json" 2>/dev/null || true
else
    skip oracle_track_b "reference venv ($REF_VENV) with official faiss-cpu not present; semantic-equivalence oracle skipped (rerun with FAISS_REF_VENV set)"
fi

# --- 5. API surface diff vs committed official reference -----------------------
step api_dump "$PY" "$REPO/tools/api_coverage.py" dump --out "$RES/surface_mars_now.json"
step api_diff "$PY" "$REPO/tools/api_coverage.py" diff \
    --mars "$RES/surface_mars_now.json" \
    --ref  "$REPO/coverage/surface_official.json" \
    --csv  "$RES/api_coverage.csv" \
    --json "$RES/api_coverage.json"

# --- 6. index family coverage recompute ----------------------------------------
step indexes "$PY" "$REPO/tools/api_coverage.py" indexes \
    --mars          "$RES/surface_mars_now.json" \
    --official      "$REPO/coverage/surface_official.json" \
    --upstream-full "$REPO/coverage/surface_upstream_full.json" \
    --cpp-dir       "$REPO/faiss" \
    --csv           "$RES/index_coverage.csv"

echo
echo "=============================================="
echo "SUMMARY: PASS=$PASS FAIL=$FAIL SKIP=$SKIP"
echo "logs: $RES/"
if [ "$FAIL" -ne 0 ]; then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: PASS"
exit 0