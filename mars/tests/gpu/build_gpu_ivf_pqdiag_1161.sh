#!/bin/bash
# Build (link only) faiss 1.16.1 Mars GPU IVFPQ tie-diagnostic binary.
SRC=$HOME/gpu_ivf_pqdiag_test.cpp
BUILD=$HOME/faiss-1.16.1-build/build-gpu
SRCINC=$HOME/faiss-1.16.1-build/src
OUT=$HOME/gpu_ivf_pqdiag_test_1161
OPENBLAS_DIR=$HOME/faiss-mars-build/wheel_src/faiss
KIT=$HOME/fa-cuda-kit

g++ -std=c++20 -O2 \
  -I"$SRCINC" -I"$KIT/include" -I/opt/hpcc/include -I/opt/hpcc/include/hcr \
  "$SRC" -o "$OUT" \
  -Wl,--start-group -L"$BUILD/faiss" -lfaiss -Wl,--end-group \
  -L"$OPENBLAS_DIR" -l:libopenblas.so.0 \
  -L"$KIT/lib64" -lcudart -lcublas -lcufft \
  -Wl,--no-as-needed -L/opt/hpcc-3.10.2/lib -L/opt/hpcc/lib64 -lhccompiler -lsymbol_cu -lruntime_cu \
  -lpthread -ldl -lm -fopenmp -no-pie 2>&1
LR=$?
echo "LINK_RC=$LR"
exit $LR