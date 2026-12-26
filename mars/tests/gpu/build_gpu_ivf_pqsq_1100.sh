#!/bin/bash
# Build (link only) faiss 1.10.0 Mars GPU IVFPQ+IVFSQ verification binary.
# Mirrors gpu_ivf_build.sh link recipe; run is deferred to the GPU queue.
SRC=$HOME/gpu_ivf_pqsq_test.cpp
BUILD=$HOME/faiss-1.10.0-build/build-gpu
OUT=$HOME/gpu_ivf_pqsq_test_1100
OPENBLAS_DIR=$HOME/faiss-mars-build/wheel_src/faiss
KIT=$HOME/fa-cuda-kit

g++ -std=c++20 -O2 \
  -I$HOME/faiss-1.10.0-build \
  -I"$KIT/include" \
  -I/opt/hpcc/include -I/opt/hpcc/include/hcr \
  "$SRC" -o "$OUT" \
  -Wl,--start-group -L"$BUILD/faiss" -L"$BUILD/faiss/gpu" -lfaiss_gpu -lfaiss -Wl,--end-group \
  -L"$OPENBLAS_DIR" -l:libopenblas.so.0 \
  -L"$KIT/lib64" -lcudart -lcublas -lcufft \
  -Wl,--no-as-needed -L/opt/hpcc-3.10.2/lib -L/opt/hpcc/lib64 -lhccompiler -lsymbol_cu -lruntime_cu \
  -lpthread -ldl -lm -fopenmp -no-pie 2>&1
LR=$?
echo "LINK_RC=$LR"
exit $LR