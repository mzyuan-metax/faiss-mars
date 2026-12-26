# faiss-mars

[English](README.md)

## 1. 概述

Faiss 是一个用于高效相似度搜索和稠密向量聚类的库。它包含在任意大小的向量集合中
搜索的算法（直至可能无法全部放入 RAM 的集合），以及评估与参数调优的支持代码。
Faiss 用 C++ 编写，带有完整的 Python/numpy 封装。本仓库是 Faiss 在 Mars HTHPCC
平台上的 **CPU 路线移植**：上游 C++ 核心与 SWIG Python 绑定原样构建，
`import faiss` 与 API 使用方式不变。wheel 自足（捆绑 OpenBLAS，`$ORIGIN`
运行时解析）。

> 上游源：[facebookresearch/faiss](https://github.com/facebookresearch/faiss)
> （MIT 许可证）。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 1.16.1 | `main`、`1.16.1` | 已发布（tag `v1.16.1`） | CPU 全索引面（108 类型）+ dd 运行时 SIMD 派发 + 自足 wheel |
| 1.16.1 | `1.16.1-gpu` | 已发布（tag `v1.16.1-gpu`） | GPU 源码自建（warp-64 + cooperative_groups）；`GpuIndexFlat`/`GpuIndexIVF` 族 + GPU wheel |
| 1.10.0 | `1.10.0` | 已发布（tag `v1.10.0`） | GPU 源码自建（warp-64 + cooperative_groups）；`GpuIndexFlat` + GPU wheel |

## 2. 特性

**支持**（CPU 索引面，与官方 faiss-cpu 1.16.1 对齐）：

- 精确索引：`IndexFlatL2` / `IndexFlatIP` / `IndexBinaryFlat`
- IVF 族：`IndexIVFFlat` / `IndexIVFPQ` / `IndexIVFScalarQuantizer` /
  `IndexIVFRaBitQ` / `IndexIVFFastScan` 系列 / `IndexBinaryIVF` 等 28 类
- 图索引：`IndexHNSWFlat` / `IndexHNSWPQ` / `IndexHNSWSQ` /
  `IndexHNSWCagra`（CPU）/ `IndexNSG` 系列
- 二值族：`IndexBinaryFromFloat` / `IndexBinaryHash` / `IndexBinaryMultiHash` /
  `IndexBinaryHNSW` 等 13 类
- 量化器：`IndexPQ` / `IndexScalarQuantizer`（QT_4/5/6/8bit、QT_fp16）/
  `IndexRaBitQ` 族 / `IndexResidualQuantizer` 族
- 1.16.1 新索引面：`IndexEDEN` / `IndexPiPNN` / `IndexQINCo` /
  `IndexNNDescent` / `IndexLattice` / `IndexFlat1D` / Panorama 系列
- 组合/工具：`IndexPreTransform` / `IndexIDMap` / `IndexRefine` /
  `IndexShards` / `faiss.index_factory` / `faiss.Kmeans` / `Clustering` /
  `PCAMatrix` / 序列化 / `faiss.contrib*` 扩展包
- 度量：`METRIC_L2` / `METRIC_INNER_PRODUCT` / `METRIC_L1` / `METRIC_Linf` /
  `METRIC_Lp` / `METRIC_CKBN`
- 运行时 SIMD 动态派发（`FAISS_OPT_LEVEL=dd`：generic/AVX2/AVX-512 系列按
  CPU 能力运行时分派）；wheel 自足（捆绑 OpenBLAS，`$ORIGIN` 定位）
- 覆盖率明细：[COVERAGE.md](COVERAGE.md) 与
  [mars/reports/](mars/reports/)

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md) §7、
[COVERAGE.md](COVERAGE.md) §3）：

- GPU 索引族（`GpuIndex*`）：**GPU 分支经 warp-64 + cooperative_groups 源码
  自建已支持**（见 [mars/GPU.md](mars/GPU.md)）——`GpuIndexFlatL2`/`GpuIndexIVFFlat`
  及更宽 `GpuIndex*` 族可在 Mars GPU 上构建运行；CPU 路线 wheel（`main`）不构建
  它们。cuVS Cagra（GPU 侧）不构建
- cuvs 特有索引族（VAMANA/SCANN/tiered/ball_cover/composite）无 faiss 对应
- `IndexIVFRaBitQSSD`（磁盘 IVF）未绑定（上游 CPU wheel 同态）
- wheel 为 cp312 版本特定（未启用 abi3）
- C API / demos / benchs / tutorial 不构建（上游 wheel 同态开关）

## 3. 功能

核心能力：近似最近邻（ANN）搜索、精确 kNN 搜索、稠密向量聚类、向量量化/压缩
与相似度度量——作为官方 faiss-cpu 包的直接替代使用（安装 wheel 后
`import faiss`）。

**测试覆盖情况**（本项目涉及类别；四态清单在 [mars/reports/](mars/reports/)，
`mars/tests/run_all.sh` 一键复现）：

- 算子（索引/算法面）：**索引类型 108/108 = 100%**（vs 官方 faiss-cpu 1.16.1
  绑定面）；绝对验证 12/12 PASS（召回/精确度门禁）、官方 oracle 对拍 4/4 PASS
  （labels 100% 全等；ivfflat/hnsw/ivfpq 距离逐位一致）。
- 函数 API：**751/751 = 100.0%**（vs 官方 faiss-cpu 1.16.1 公开 API 面，
  成员级 0 不匹配）。

## 4. 提示词

```text
你在 air-gapped 真机上维护 faiss-mars（Faiss 相似度搜索库的 Mars HTHPCC
CPU 路线移植：FAISS_ENABLE_GPU=OFF + dd 运行时 SIMD 派发 + 捆绑 OpenBLAS
自足 wheel）。步骤：1) 核实工具链（g++ >= 11 支持 C++20/<bit>、Python 3.12、
离线依赖 wheels、OpenBLAS 源码树）；2) 真机同步源码树；3) 构建
`taskset -c 0-7 nice -n 10 bash build_mars.sh`；4) wheel 装专用测试 venv
（禁装生态主 venv）；5) 验证 `bash mars/tests/run_all.sh`（dd 派发/绝对验证/
官方 oracle/API 面/索引面）；6) 运行 demo
`python mars/samples/ann_search/demo.py`。约束：零源码语义改动；不动 GPU 面
（FAISS_ENABLE_GPU=OFF）；推送前过红线审计。
```

完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

CPU 路线——自足 wheel（捆绑 OpenBLAS，`$ORIGIN` 解析）：

```bash
taskset -c 0-7 nice -n 10 bash build_mars.sh
```

GPU 路线——Mars GPU 源码自建。32-lane warp 的 CUDA kernel 面经
`kWarpSize=64` + warp shuffle 改走 `cooperative_groups`、global 访存走上游
可移植 C++ 路径、PTX 位/lane 原语 C++ 化，重定向到 64-lane warp 模型：

```bash
bash build_mars_gpu.sh        # GPU 版 libfaiss（cu-bridge 工具链）
```

GPU wheel 由手工 SWIG 步骤产出（cu-bridge 的 CUDA 检测绑定 CMake 3.27，而
SWIG 的 `find_package(Python ...)` 需更高版本 CMake，故 Python 扩展在 CMake
之外构建）：`swig -DGPU_WRAPPER` → 对 `-fPIC` 的 GPU `libfaiss` 编译 wrapper
→ 链接 `_swigfaiss.so` → 打包。

前置：Mars HTHPCC 宿主机（Ubuntu 22.04 x86_64，g++ >= 11 支持 C++20）、
Python 3.12、离线依赖 wheels 与 OpenBLAS 源码树；GPU 路线另需 cu-bridge
工具链与 Mars GPU。详细步骤、环境变量与注意事项：
[mars/QUICK_START.md](mars/QUICK_START.md) 与 [mars/GPU.md](mars/GPU.md)。

## 6. 验证

```bash
bash mars/tests/run_all.sh                                # 一键全量
python tools/verify_recall.py --json verify_recall.json   # 绝对验证
```

官方 oracle 对拍另需参照 venv 装官方 faiss-cpu 参照 wheel。测试条件与逐项
数据：[AGENTS.md](AGENTS.md) §6、[COVERAGE.md](COVERAGE.md) §5、
[mars/QUICK_START.md](mars/QUICK_START.md) §2。

## 7. 运行（Demo）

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

Demo 案例：[mars/samples/](mars/samples/)（精确 vs IVF vs HNSW 召回/延迟对比，
含真机运行结果）。详细运行说明：[mars/QUICK_START.md](mars/QUICK_START.md) §3。

## 8. Requirements

- **硬件**：x86_64 宿主机（CPU 路线——无需 GPU）；运行于 Mars HTHPCC 宿主机。
- **软件**：HTHPCC SDK ≥ 3.10.2.6（验证版本；CPU 路线构建本身不依赖 GPU
  编译链）、Ubuntu 22.04 x86_64、g++ >= 11（C++20）、Python 3.12。
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| numpy | >= 1.25 | 运行时 |
| packaging | >= 21 | 运行时 |
| OpenBLAS | 0.3.34（源码，构建期） | 捆绑入 wheel（HASWELL 基线） |

精确版本：[mars/requirements.txt](mars/requirements.txt)；离线安装：
`bash mars/scripts/install_deps.sh`。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见
[Releases](../../releases) 页。许可与引用：见 [LICENSE](LICENSE)（MIT）；
若对您的研究有帮助，请引用原始工作（上游 bibtex 见
[facebookresearch/faiss](https://github.com/facebookresearch/faiss) 仓库
README）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.