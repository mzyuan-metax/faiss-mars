#!/usr/bin/env bash
# build_mars_gpu.sh — faiss 1.10.0 → Mars HTHPCC GPU build orchestration.
#
# Route: SOURCE-BUILT GPU (not the vendor package). Key enablers (all real-card
# verified, GpuIndexFlatL2 == CPU reference to 5.7e-6):
#   - kWarpSize = 64  (faiss/gpu/utils/DeviceDefs.cuh) — Mars warp is 64-lane
#   - warp shuffle via cooperative_groups::tiled_partition<64>
#     (faiss/gpu/utils/WarpShuffles.cuh) — raw CUDA __shfl_*_sync uses a 32-bit
#     mask and cannot address a 64-lane warp
#   - global load/store via upstream USE_AMD_ROCM C++ path
#     (LoadStoreOperators.cuh / PQCodeLoad.cuh)
#   - PtxUtils.cuh bit/lane primitives in portable C++ (htcc inline-asm is `r`-only)
#   - StandardGpuResources warpSize assert accepts 64
# See sdk-patches recipe `htcc-warp64-cooperative-groups.md` (GAPS #23).
#
# Requirements (Mars HTHPCC environment):
#   - SDK at /opt/hpcc with cu-bridge at /opt/hpcc/tools/cu-bridge
#   - cmake 3.27.x  (newer cmake breaks the cu-bridge CUDA compiler detection)
#   - OpenBLAS shared lib (faiss find_package(BLAS REQUIRED))
#   - a cu-bridge CUDA-compat kit exposing bin/nvcc + include/ + lib64/
#
# Env overrides: HPCC_PATH, CUDA_KIT, OPENBLAS, HC_STUBS, BUILD_DIR
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
HPCC="${HPCC_PATH:-/opt/hpcc}"
CUDBRIDGE="$HPCC/tools/cu-bridge"
CUDA_KIT="${CUDA_KIT:-$HOME/fa-cuda-kit}"
OPENBLAS="${OPENBLAS:-$HOME/faiss-mars-build/wheel_src/faiss/libopenblas.so.0}"
HC_STUBS="${HC_STUBS:-$HOME/hc-stubs}"
BUILD_DIR="${BUILD_DIR:-$HERE/build-gpu}"

# Include path the cu-bridge bridge layer needs (runtime type headers live in hcr/).
INC="-I$HC_STUBS -I$HPCC/include -I$HPCC/include/hcr"

export CUDA_PATH="$CUDA_KIT" HPCC_PATH="$HPCC" CUCC_PATH="$CUDBRIDGE"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$HERE" \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_PYTHON=OFF \
  -DBUILD_TESTING=OFF \
  -DFAISS_ENABLE_EXTRAS=OFF \
  -DFAISS_ENABLE_MKL=OFF \
  -DFAISS_OPT_LEVEL=generic \
  -DCMAKE_CUDA_FLAGS="$INC -std=c++17 -DFAISS_MARS_NO_CP_ASYNC" \
  -DCMAKE_CXX_FLAGS="$INC" \
  -DBLAS_LIBRARIES="$OPENBLAS" \
  -DLAPACK_LIBRARIES="$OPENBLAS"

cmake --build . --target faiss -j "$(nproc)"

echo
echo "Built:"
echo "  $BUILD_DIR/faiss/libfaiss.a"
echo "  (GPU objects linked into libfaiss.a on this version line)"