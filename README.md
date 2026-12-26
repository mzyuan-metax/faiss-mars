# faiss-mars

[中文版](README_CN.md)

## 1. Overview

Faiss is a library for efficient similarity search and clustering of dense
vectors. It contains algorithms that search in sets of vectors of any size, up
to ones that possibly do not fit in RAM, plus supporting code for evaluation
and parameter tuning. Faiss is written in C++ with complete Python/numpy
wrappers. This repository is the **CPU-route port of Faiss to the Mars HTHPCC
platform**: the upstream C++ core and SWIG Python bindings are built as-is,
and `import faiss` plus the API usage stay unchanged. The wheel is
self-contained (bundled OpenBLAS, `$ORIGIN` runtime resolution).

> Upstream source: [facebookresearch/faiss](https://github.com/facebookresearch/faiss)
> (MIT License).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 1.16.1 | `main`, `1.16.1` | Released (tag `v1.16.1`) | Full CPU index surface (108 types) + dd runtime SIMD dispatch + self-contained wheel |
| 1.16.1 | `1.16.1-gpu` | Released (tag `v1.16.1-gpu`) | GPU source build (warp-64 + cooperative_groups); `GpuIndexFlat`/`GpuIndexIVF` family + GPU wheel |
| 1.10.0 | `1.10.0` | Released (tag `v1.10.0`) | GPU source build (warp-64 + cooperative_groups); `GpuIndexFlat` + GPU wheel |

## 2. Features

**Supported** (CPU index surface, aligned with the official faiss-cpu 1.16.1):

- Exact indexes: `IndexFlatL2` / `IndexFlatIP` / `IndexBinaryFlat`
- IVF family: `IndexIVFFlat` / `IndexIVFPQ` / `IndexIVFScalarQuantizer` /
  `IndexIVFRaBitQ` / `IndexIVFFastScan` series / `IndexBinaryIVF` (28 types)
- Graph indexes: `IndexHNSWFlat` / `IndexHNSWPQ` / `IndexHNSWSQ` /
  `IndexHNSWCagra` (CPU) / `IndexNSG` series
- Binary family: `IndexBinaryFromFloat` / `IndexBinaryHash` /
  `IndexBinaryMultiHash` / `IndexBinaryHNSW` (13 types)
- Quantizers: `IndexPQ` / `IndexScalarQuantizer` (QT_4/5/6/8bit, QT_fp16) /
  `IndexRaBitQ` family / `IndexResidualQuantizer` family
- New 1.16.1 surfaces: `IndexEDEN` / `IndexPiPNN` / `IndexQINCo` /
  `IndexNNDescent` / `IndexLattice` / `IndexFlat1D` / Panorama series
- Composition/tools: `IndexPreTransform` / `IndexIDMap` / `IndexRefine` /
  `IndexShards` / `faiss.index_factory` / `faiss.Kmeans` / `Clustering` /
  `PCAMatrix` / serialization / `faiss.contrib*` extensions
- Metrics: `METRIC_L2` / `METRIC_INNER_PRODUCT` / `METRIC_L1` / `METRIC_Linf` /
  `METRIC_Lp` / `METRIC_CKBN`
- Runtime SIMD dynamic dispatch (`FAISS_OPT_LEVEL=dd`: generic/AVX2/AVX-512
  tiers selected at runtime by CPU capability); self-contained wheel
- Coverage details: [COVERAGE.md](COVERAGE.md) and
  [mars/reports/](mars/reports/)

**Not supported / known limits** (details: [AGENTS.md](AGENTS.md) §7,
[COVERAGE.md](COVERAGE.md) §3):

- GPU index families (`GpuIndex*`): **supported on the GPU branches** through the
  warp-64 + cooperative_groups source-build adaptation
  ([mars/GPU.md](mars/GPU.md)) — `GpuIndexFlatL2`/`GpuIndexIVFFlat` and the
  wider `GpuIndex*` family build and run on Mars GPU; the CPU-route wheel
  (`main`) does not build them. cuVS Cagra (GPU side) is not built
- cuVS-specific index families (VAMANA/SCANN/tiered/ball_cover/composite)
  have no faiss counterpart
- `IndexIVFRaBitQSSD` (disk IVF) not bound (same as the upstream CPU wheel)
- Wheel is cp312-specific (abi3 not enabled)
- C API / demos / benchs / tutorial not built (same toggles as the upstream
  wheel)

## 3. Functionality

Core capabilities: approximate nearest neighbor (ANN) search, exact kNN
search, dense vector clustering, vector quantization/compression, and
similarity metrics — usable as a drop-in replacement for the official
faiss-cpu package (`pip install` the wheel, `import faiss`).

**Test coverage** (categories involved in this project; four-state lists in
[mars/reports/](mars/reports/), reproducible via `mars/tests/run_all.sh`):

- Operators (index/algorithm surface): **108/108 index types = 100%** vs the
  official faiss-cpu 1.16.1 binding surface; absolute verification 12/12 PASS
  (recall/exactness gates) and official-oracle comparison 4/4 PASS (labels
  100% identical; distances bit-identical for ivfflat/hnsw/ivfpq).
- Function API: **751/751 = 100.0%** vs the official faiss-cpu 1.16.1 public
  API surface (0 member-level mismatches).

## 4. Prompt

```text
You are maintaining faiss-mars (CPU-route port of the Faiss similarity
search library to Mars HTHPCC: FAISS_ENABLE_GPU=OFF + dd runtime SIMD
dispatch + self-contained wheel with bundled OpenBLAS) on an air-gapped
real machine. Steps: 1) verify the toolchain (g++ >= 11 with C++20/<bit>,
Python 3.12, offline dependency wheels, OpenBLAS source tree); 2) sync the
source tree to the real machine; 3) build with
`taskset -c 0-7 nice -n 10 bash build_mars.sh`; 4) install the wheel into a
dedicated test venv (never the ecosystem main venv); 5) verify with
`bash mars/tests/run_all.sh` (dd dispatch / absolute track / official
oracle / API surface / index surface); 6) run the demo
`python mars/samples/ann_search/demo.py`. Constraints: zero source semantic
changes; no GPU surface (FAISS_ENABLE_GPU=OFF); run the red-line audit
before pushing.
```

Full prompt and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

CPU route — self-contained wheel (bundled OpenBLAS, `$ORIGIN` resolution):

```bash
taskset -c 0-7 nice -n 10 bash build_mars.sh
```

GPU route — Mars GPU source build. The 32-lane warp CUDA kernel surface is
retargeted to the 64-lane warp model via `kWarpSize=64` + warp shuffles routed
through `cooperative_groups`, global-memory access through the upstream portable
C++ path, and PTX bit/lane primitives rewritten in C++:

```bash
bash build_mars_gpu.sh        # GPU-enabled libfaiss (cu-bridge toolchain)
```

The GPU wheel is produced by a manual-SWIG step (the cu-bridge CUDA detection
pins CMake 3.27 while the SWIG `find_package(Python ...)` needs a newer CMake,
so the Python extension is built outside CMake): `swig -DGPU_WRAPPER` → compile
the wrapper against a `-fPIC` GPU `libfaiss` → link `_swigfaiss.so` → pack.

Prerequisites: Mars HTHPCC host (Ubuntu 22.04 x86_64, g++ >= 11 with C++20),
Python 3.12, offline dependency wheels and the OpenBLAS source tree; the GPU
route additionally needs the cu-bridge toolchain and a Mars GPU. Detailed
steps, environment variables and notes: [mars/QUICK_START.md](mars/QUICK_START.md)
and [mars/GPU.md](mars/GPU.md).

## 6. Verify

```bash
bash mars/tests/run_all.sh                                # one-click full suite
python tools/verify_recall.py --json verify_recall.json   # absolute track
```

The oracle comparison additionally needs the official faiss-cpu reference
wheel in a separate venv. Detailed conditions and data:
[AGENTS.md](AGENTS.md) §6, [COVERAGE.md](COVERAGE.md) §5,
[mars/QUICK_START.md](mars/QUICK_START.md) §2.

## 7. Run (Demo)

```bash
pip install faiss-1.16.1+faiss1.16.1.hpcc3.10.2.6-cp312-cp312-manylinux_2_35_x86_64.whl
```

```python
import faiss, numpy as np
d = 64
xb = np.random.random((10000, d)).astype("float32")
xq = np.random.random((10, d)).astype("float32")
index = faiss.IndexFlatL2(d)
index.add(xb)
D, I = index.search(xq, 5)
```

Demo cases: [mars/samples/](mars/samples/) (exact vs IVF vs HNSW recall and
latency comparison, with real-machine run results). Detailed run notes:
[mars/QUICK_START.md](mars/QUICK_START.md) §3.

## 8. Requirements

- **Hardware**: x86_64 host (CPU route — no GPU required); runs on Mars
  HTHPCC hosts.
- **Software**: HTHPCC SDK ≥ 3.10.2.6 (validated version; the CPU-route
  build itself does not depend on GPU compilation), Ubuntu 22.04 x86_64,
  g++ >= 11 (C++20), Python 3.12.
- **Key dependencies**:

| Dependency | Version | Note |
|---|---|---|
| numpy | >= 1.25 | runtime |
| packaging | >= 21 | runtime |
| OpenBLAS | 0.3.34 (source, build-time) | bundled into the wheel (HASWELL baseline) |

Exact versions: [mars/requirements.txt](mars/requirements.txt); offline
install: `bash mars/scripts/install_deps.sh`.

## 9. Release

Each version is published as a tag with the prebuilt wheel attached; see the
[Releases](../../releases) page. License and citation: see
[LICENSE](LICENSE) (MIT); if this work helps your research, please cite the
original work (upstream bibtex in the
[facebookresearch/faiss](https://github.com/facebookresearch/faiss) README).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.