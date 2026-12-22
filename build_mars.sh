#!/usr/bin/env bash
# =============================================================================
# build_mars.sh — faiss-mars wheel build orchestrator (Mars HTHPCC host)
#
# Builds the faiss CPU core + SWIG Python bindings from this tree and packs a
# self-contained wheel:
#
#   faiss-<ver>+faiss<ver>.hpcc<SDK>-cp312-cp312-manylinux_2_35_x86_64.whl
#
# Pipeline (all on-host, no network needed once deps are staged):
#   0. preflight     compiler/C++20 feature probes, tool presence
#   1. build venv    offline pip install from a staged wheel dir (DEPS_DIR)
#   2. OpenBLAS      source build (BLAS+LAPACK provider; faiss requires both)
#   3. cmake         faiss core + python bindings (FAISS_ENABLE_GPU=OFF,
#                    FAISS_OPT_LEVEL=dd runtime SIMD dispatch)
#   4. install       cmake --install -> staging (faiss/ package tree)
#   5. bundle        OpenBLAS lib into faiss/ ($ORIGIN RPATH, auditwheel-free)
#   6. wheel         pyproject scaffolding + pip wheel (--no-build-isolation)
#
# Usage:
#   DEPS_DIR=~/faiss-mars-deps OPENBLAS_SRC=~/openblas-src ./build_mars.sh
#
# Env overrides (defaults shown):
#   PY_BASE=/opt/conda/bin/python3.12   base interpreter for the build venv
#   VENV=$HOME/venv-faiss               build venv (cmake/ninja/swig/numpy/…)
#   DEPS_DIR=$HOME/faiss-mars-deps      offline wheel dir (build tools+numpy)
#   OPENBLAS_SRC=$HOME/openblas-src     OpenBLAS source tree (v0.3.34 used)
#   OPENBLAS_TARGET=HASWELL             OpenBLAS TARGET (broad AVX2/FMA baseline)
#   BUILD_DIR=$HOME/faiss-mars-build    cmake build/staging/wheel output root
#   JOBS=16                             parallel jobs
#   HPCC=/opt/hpcc                      SDK root (version stamp source)
#   SKIP_OPENBLAS=0                     set 1 to reuse an existing build
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BASE="${PY_BASE:-/opt/conda/bin/python3.12}"
VENV="${VENV:-$HOME/venv-faiss}"
DEPS_DIR="${DEPS_DIR:-$HOME/faiss-mars-deps}"
OPENBLAS_SRC="${OPENBLAS_SRC:-$HOME/openblas-src}"
OPENBLAS_TARGET="${OPENBLAS_TARGET:-HASWELL}"
BUILD_DIR="${BUILD_DIR:-$HOME/faiss-mars-build}"
JOBS="${JOBS:-16}"
HPCC="${HPCC:-/opt/hpcc}"
SKIP_OPENBLAS="${SKIP_OPENBLAS:-0}"

BUILD="$BUILD_DIR/build"
STAGING="$BUILD_DIR/staging"
WHEEL_OUT="$BUILD_DIR/dist"
LOG_DIR="$BUILD_DIR/logs"
mkdir -p "$BUILD_DIR" "$LOG_DIR"
# venv tools (cmake/ninja/swig) must be on PATH for CMake discovery
export PATH="$VENV/bin:$PATH"

log() { echo "[build_mars] $(date '+%H:%M:%S') $*"; }

# -----------------------------------------------------------------------------
log "step 0: preflight"
[ -x "$PY_BASE" ] || { echo "FATAL: base interpreter not found: $PY_BASE"; exit 1; }
"$PY_BASE" -c 'import sys; assert sys.version_info[:2]==(3,12), sys.version' \
  || { echo "FATAL: need Python 3.12 base interpreter"; exit 1; }
command -v g++ >/dev/null || { echo "FATAL: g++ not found"; exit 1; }
g++ --version | head -1

# C++20 library feature probes (faiss core needs <bit>; atomic_ref is
# feature-macro-guarded upstream, so only <bit> is a hard gate).
cat > "$BUILD_DIR/.probe_bit.cpp" <<'EOF'
#include <bit>
int main() {
    // <bit> present + core operations constexpr-evaluable (faiss core uses
    // std::countr_zero / std::popcount / std::bit_width in SIMD paths).
    static_assert(std::countr_zero(8u) == 3);
    static_assert(std::popcount(0xFu) == 4);
    static_assert(std::bit_width(0xFFu) == 8);
    return 0;
}
EOF
if ! g++ -std=c++20 -o "$BUILD_DIR/.probe_bit" "$BUILD_DIR/.probe_bit.cpp" 2>"$LOG_DIR/probe_bit.log"; then
    echo "FATAL: g++ lacks C++20 <bit> support (faiss core requirement):"
    cat "$LOG_DIR/probe_bit.log"
    exit 1
fi
log "preflight OK: g++ C++20 <bit> probe passed"

# -----------------------------------------------------------------------------
log "step 1: build venv ($VENV)"
if [ ! -x "$VENV/bin/python" ]; then
    "$PY_BASE" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --no-index --find-links "$DEPS_DIR" \
    pip setuptools wheel cmake ninja swig numpy packaging
"$VENV/bin/cmake" --version | head -1
"$VENV/bin/swig" -version 2>&1 | head -2 || true
NUMPY_VER="$("$VENV/bin/python" -c 'import numpy; print(numpy.__version__)')"
log "venv ready: numpy $NUMPY_VER"

# -----------------------------------------------------------------------------
log "step 2: OpenBLAS ($OPENBLAS_TARGET, USE_OPENMP=1)"
OPENBLAS_BUILD="$BUILD_DIR/openblas"
if [ "$SKIP_OPENBLAS" = "1" ] && [ -d "$OPENBLAS_BUILD" ]; then
    log "SKIP_OPENBLAS=1: reusing $OPENBLAS_BUILD"
else
    mkdir -p "$OPENBLAS_BUILD"
    # rsync/cp source in (keep $OPENBLAS_SRC pristine)
    if [ ! -f "$OPENBLAS_BUILD/Makefile" ]; then
        rsync -a --delete --exclude '.git' "$OPENBLAS_SRC"/ "$OPENBLAS_BUILD/src"/
    fi
    make -C "$OPENBLAS_BUILD/src" -j"$JOBS" TARGET="$OPENBLAS_TARGET" USE_OPENMP=1 \
        > "$LOG_DIR/openblas.log" 2>&1 || { echo "FATAL: OpenBLAS build failed"; tail -30 "$LOG_DIR/openblas.log"; exit 1; }
fi
# Locate the built shared library + its SONAME (bundling must match DT_NEEDED).
# OpenBLAS drops the real lib in the source root (src/libopenblas_<target>...so);
# -type f skips the libopenblas.so(.0) symlinks pointing at it.
OPENBLAS_LIB="$(find "$OPENBLAS_BUILD/src" -maxdepth 1 -name 'libopenblas*.so*' ! -name '*.a' -type f 2>/dev/null | sort | tail -1 || true)"
[ -n "$OPENBLAS_LIB" ] || { echo "FATAL: OpenBLAS lib not found under $OPENBLAS_BUILD/src/lib"; exit 1; }
OPENBLAS_SONAME="$(objdump -p "$OPENBLAS_LIB" | awk '/SONAME/{print $2}')"
[ -n "$OPENBLAS_SONAME" ] || { echo "FATAL: OpenBLAS lib has no SONAME"; exit 1; }
log "OpenBLAS: $OPENBLAS_LIB (soname $OPENBLAS_SONAME)"

# -----------------------------------------------------------------------------
log "step 3: cmake configure+build (FAISS_OPT_LEVEL=dd, GPU off)"
# Version.txt may carry a "Version:" prefix; keep only the dotted number.
SDK_VER="$(cat "$HPCC"/Version.txt 2>/dev/null | sed 's/[^0-9.]//g' | head -1 || true)"
[ -n "$SDK_VER" ] || SDK_VER="$(cat /opt/hpcc-*/Version.txt 2>/dev/null | head -1 | sed 's/[^0-9.]//g' || true)"
[ -n "$SDK_VER" ] || { echo "FATAL: cannot determine SDK version from $HPCC"; exit 1; }
UPSTREAM_VER="$(sed -n 's/^ *VERSION \([0-9.]*\).*/\1/p' "$HERE/CMakeLists.txt" | head -1)"
[ -n "$UPSTREAM_VER" ] || { echo "FATAL: cannot read upstream version from CMakeLists.txt"; exit 1; }
log "upstream=$UPSTREAM_VER sdk=$SDK_VER"

# CLEAN_BUILD=1 (default): wipe build/staging dirs first (clean rebuild).
# CLEAN_BUILD=0: resume an existing build dir (ninja incremental).
CLEAN_BUILD="${CLEAN_BUILD:-1}"
if [ "$CLEAN_BUILD" = "1" ]; then
    rm -rf "$BUILD" "$STAGING"
fi
mkdir -p "$BUILD" "$STAGING"
"$VENV/bin/cmake" -S "$HERE" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$STAGING" \
    -DFAISS_ENABLE_GPU=OFF \
    -DFAISS_ENABLE_PYTHON=ON \
    -DFAISS_ENABLE_MKL=OFF \
    -DFAISS_ENABLE_EXTRAS=OFF \
    -DFAISS_ENABLE_C_API=OFF \
    -DFAISS_ENABLE_SVS=OFF \
    -DFAISS_ENABLE_DISK_IVF=OFF \
    -DFAISS_OPT_LEVEL=dd \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTING=OFF \
    -DBLAS_LIBRARIES="$OPENBLAS_LIB" \
    -DLAPACK_LIBRARIES="$OPENBLAS_LIB" \
    -DPython3_EXECUTABLE="$VENV/bin/python" \
    -DSWIG_EXECUTABLE="$VENV/bin/swig" \
    -DCMAKE_MAKE_PROGRAM="$VENV/bin/ninja" \
    -DCMAKE_INSTALL_RPATH='$ORIGIN' \
    > "$LOG_DIR/cmake_configure.log" 2>&1 \
    || { echo "FATAL: cmake configure failed"; tail -40 "$LOG_DIR/cmake_configure.log"; exit 1; }

"$VENV/bin/cmake" --build "$BUILD" -j"$JOBS" > "$LOG_DIR/cmake_build.log" 2>&1 \
    || { echo "FATAL: cmake build failed"; tail -40 "$LOG_DIR/cmake_build.log"; exit 1; }
log "cmake build OK"

# -----------------------------------------------------------------------------
log "step 4: cmake install -> $STAGING"
"$VENV/bin/cmake" --install "$BUILD" > "$LOG_DIR/cmake_install.log" 2>&1 \
    || { echo "FATAL: cmake install failed"; tail -40 "$LOG_DIR/cmake_install.log"; exit 1; }
ls "$STAGING/faiss/" | head -20

# -----------------------------------------------------------------------------
log "step 5: bundle OpenBLAS into the package"
# libfaiss.so carries RUNPATH=$ORIGIN (CMAKE_INSTALL_RPATH); drop the OpenBLAS
# lib next to it under its SONAME so the loader resolves it in-place
# (self-contained wheel, no auditwheel repair needed).
cp -f "$OPENBLAS_LIB" "$STAGING/faiss/$OPENBLAS_SONAME"
readelf -d "$STAGING/faiss/libfaiss.so" | grep -E 'R(UN)?PATH|NEEDED' || true

# -----------------------------------------------------------------------------
log "step 6: wheel assembly"
# Mars version identifier (local segment). Dot form matches the ecosystem
# torch wheel precedent (`+torch2.13.1.hpcc3.10.2.6` in fa-venv) and keeps the
# wheel filename unambiguous (hyphens in local segments would collide with the
# PEP 427 filename field separators).
LOCAL_VER="faiss${UPSTREAM_VER}.hpcc${SDK_VER}"
WHEEL_SRC="$BUILD_DIR/wheel_src"
rm -rf "$WHEEL_SRC"
mkdir -p "$WHEEL_SRC"
cp -r "$STAGING/faiss" "$WHEEL_SRC/faiss"
cp "$HERE/LICENSE" "$WHEEL_SRC/LICENSE"
[ -f "$HERE/THIRD_PARTY_NOTICES" ] && cp "$HERE/THIRD_PARTY_NOTICES" "$WHEEL_SRC/THIRD_PARTY_NOTICES"
cat > "$WHEEL_SRC/pyproject.toml" <<EOF
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "faiss"
version = "${UPSTREAM_VER}+${LOCAL_VER}"
description = "A library for efficient similarity search and clustering of dense vectors (Mars HTHPCC CPU build)."
readme = "README.mars.md"
license = "MIT"
license-files = ["LICENSE", "THIRD_PARTY_NOTICES"]
requires-python = ">=3.10"
dependencies = ["numpy>=1.25", "packaging"]

[tool.setuptools]
packages = ["faiss", "faiss.contrib", "faiss.contrib.torch",
            "faiss.contrib.e_means", "faiss.contrib.optimal_kmeans"]

[tool.setuptools.package-data]
# *.so.* covers the bundled OpenBLAS (libopenblas.so.0); upstream setup.py
# parity for the contrib data files (READMEs, figures).
faiss = ["*.so", "*.so.*", "*.pyi", "py.typed"]
"faiss.contrib.torch" = ["*"]
"faiss.contrib.e_means" = ["*", "figure/*"]
"faiss.contrib.optimal_kmeans" = ["*"]
EOF
cat > "$WHEEL_SRC/README.mars.md" <<EOF
faiss ${UPSTREAM_VER} built for the Mars HTHPCC platform (CPU indexes,
runtime SIMD dispatch). Local version: ${LOCAL_VER}.
EOF
mkdir -p "$WHEEL_OUT"
rm -f "$WHEEL_OUT"/faiss-*.whl "$WHEEL_OUT"/SHA256SUMS
"$VENV/bin/python" -m pip wheel --no-index --no-deps --no-build-isolation \
    -w "$WHEEL_OUT" "$WHEEL_SRC" > "$LOG_DIR/pip_wheel.log" 2>&1 \
    || { echo "FATAL: wheel build failed"; tail -40 "$LOG_DIR/pip_wheel.log"; exit 1; }

WHEEL="$(ls "$WHEEL_OUT"/faiss-*.whl | head -1)"
# The wheel is assembled from prebuilt artifacts (no build_ext step), so
# setuptools tags it py3-none-any. Restamp the real tags: the bundled
# _swigfaiss.so is a CPython 3.12 x86_64 extension; built on glibc 2.35 with
# only system libs + the bundled OpenBLAS as dependencies -> manylinux_2_35.
PY_TAG="$("$VENV/bin/python" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
if [[ "$WHEEL" == *-py3-none-any.whl || "$WHEEL" == *-linux_x86_64.whl ]]; then
    NEW="$(echo "$WHEEL" | sed -E "s/-(py3-none-any|linux_x86_64)\.whl$/-${PY_TAG}-${PY_TAG}-manylinux_2_35_x86_64.whl/")"
    mv "$WHEEL" "$NEW"
    WHEEL="$NEW"
fi
log "wheel: $WHEEL"
ls -lh "$WHEEL"
sha256sum "$WHEEL" | tee "$WHEEL_OUT/SHA256SUMS"
log "DONE"