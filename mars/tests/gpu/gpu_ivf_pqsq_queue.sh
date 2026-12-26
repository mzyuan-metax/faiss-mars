#!/bin/bash
# Queue for an idle GPU card, then run the faiss Mars GPU IVFPQ+IVFSQ
# verification binaries (1.16.1 + 1.10.0).
#
# Discipline (AGENTS.md / mars-hpcc-offline-build):
#   - poll WITHOUT holding the lock (do not block other jobs while waiting);
#   - on finding an idle card: acquire flock $HOME/.gpu-test.lock,
#     re-verify the card is still idle under the lock, then run (lock held
#     across the run only); stale candidate -> release and re-poll;
#   - ht-smi Process-section scoped idle check; pin to the idle card via
#     CUDA_VISIBLE_DEVICES; never run on a card with external load (no grab);
#   - results appended to $HOME/gpu_ivf_pqsq_result.log;
#   - timeout-wrapped runs; lock released on exit.
set -u

LOCK=$HOME/.gpu-test.lock
RESULT=$HOME/gpu_ivf_pqsq_result.log
POLL=60
MAX_WAIT=7200  # 2h polling budget

# Process-section scoped checks (avoid false busy from other ht-smi tables).
proc_section() { ht-smi 2>/dev/null | awk '/Process:/{f=1} f'; }
card_has_proc() { proc_section | grep -qE "^\|[[:space:]]+$1[[:space:]]+[0-9]"; }
card_idle() { ! card_has_proc "$1"; }
all_idle() { ! proc_section | grep -qE "^\|[[:space:]]+[01][[:space:]]+[0-9]"; }

run_tests() {  # $1 = card
    export CUDA_VISIBLE_DEVICES="$1"
    export HPCC_PATH=/opt/hpcc
    export LD_LIBRARY_PATH="$HOME/fa-cuda-kit/lib64:/opt/hpcc-3.10.2/lib:/opt/hpcc/lib64:$HOME/faiss-mars-build/wheel_src/faiss:${LD_LIBRARY_PATH:-}"
    for BIN in $HOME/gpu_ivf_pqsq_test_1161 $HOME/gpu_ivf_pqsq_test_1100; do
        if [ -x "$BIN" ]; then
            echo "== ${BIN} ==" >> "$RESULT"
            timeout 300 "$BIN" >> "$RESULT" 2>&1
            echo "RUN_RC=$? (${BIN})" >> "$RESULT"
        else
            echo "== ${BIN} MISSING; skipped ==" >> "$RESULT"
        fi
    done
}

DEADLINE=$(( $(date +%s) + MAX_WAIT ))
echo "[queue] $(date '+%F %T') polling for idle GPU (every ${POLL}s, budget ${MAX_WAIT}s)" >> "$RESULT"

while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    CARD=""
    if all_idle; then
        CARD=0
    else
        for c in 0 1; do
            if card_idle "$c"; then CARD=$c; break; fi
        done
    fi
    if [ -z "$CARD" ]; then sleep "$POLL"; continue; fi

    exec 9>"$LOCK"
    flock 9
    if card_idle "$CARD"; then
        echo "[queue] $(date '+%F %T') running on card ${CARD} (lock held)" >> "$RESULT"
        run_tests "$CARD"
        echo "[queue] $(date '+%F %T') done; releasing lock" >> "$RESULT"
        exit 0
    fi
    # stale candidate (card busy again before lock): release and re-poll
    flock -u 9
    exec 9>&-
    sleep "$POLL"
done

echo "[queue] $(date '+%F %T') TIMEOUT: no idle card within ${MAX_WAIT}s; abort (no grab)" >> "$RESULT"
exit 2