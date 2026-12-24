#!/usr/bin/env bash
# install_deps.sh — faiss-mars 运行依赖安装（离线感知）。
#
# 真机（air-gapped）：从本地 wheelhouse 离线安装（--no-index --find-links）。
# 有网环境：回退 PyPI 常规安装。
#
# 用法：
#   bash mars/scripts/install_deps.sh [python] [wheelhouse_dir]
# 例：
#   bash mars/scripts/install_deps.sh ~/venv-faiss-test/bin/python ~/faiss-mars-work-src/deps
set -eu

PY="${1:-python3}"
WH="${2:-$HOME/faiss-mars-work-src/deps}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"

if [ ! -x "$PY" ] && ! command -v "$PY" >/dev/null; then
    echo "FATAL: python interpreter not found: $PY" >&2
    exit 2
fi

if [ -d "$WH" ] && [ -n "$(ls -A "$WH" 2>/dev/null)" ]; then
    echo "[offline] installing from wheelhouse: $WH"
    "$PY" -m pip install --no-index --find-links "$WH" -r "$REQ"
else
    echo "[online] wheelhouse not found at $WH — falling back to PyPI"
    "$PY" -m pip install -r "$REQ"
fi

"$PY" -c "import numpy, packaging, faiss; print('deps OK: numpy', numpy.__version__, '| faiss', faiss.__version__)"