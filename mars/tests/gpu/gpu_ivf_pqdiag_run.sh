#!/bin/bash
# One-shot: acquire GPU-test lock, verify idle card (no grab), run the
# faiss Mars GPU IVFPQ tie diagnostic. Results -> gpu_ivf_pqdiag_result.log.
set -u
LOCK=$HOME/.gpu-test.lock
RESULT=$HOME/gpu_ivf_pqdiag_result.log

exec 9>"$LOCK"
flock 9  # queued wait, held across the run

# card-aware selection: first idle card; abort only if ALL cards busy (no grab)
CARD=""
for c in 0 1; do
    if ! ht-smi 2>/dev/null | awk '/Process:/{f=1} f' | grep -qE "^\|[[:space:]]+${c}[[:space:]]+[0-9]"; then
        CARD=$c
        break
    fi
done
if [ -z "$CARD" ]; then
    echo "[diag] $(date '+%F %T') all cards busy; abort (no grab)" >> "$RESULT"
    exit 2
fi

echo "[diag] $(date '+%F %T') running on card ${CARD} (lock held)" >> "$RESULT"
export CUDA_VISIBLE_DEVICES="$CARD"
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH="$HOME/fa-cuda-kit/lib64:/opt/hpcc-3.10.2/lib:/opt/hpcc/lib64:$HOME/faiss-mars-build/wheel_src/faiss:${LD_LIBRARY_PATH:-}"
timeout 120 $HOME/gpu_ivf_pqdiag_test_1161 >> "$RESULT" 2>&1
echo "RUN_RC=$?" >> "$RESULT"
echo "[diag] $(date '+%F %T') done; releasing lock" >> "$RESULT"