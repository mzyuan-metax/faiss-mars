# faiss-mars

## 概述

Faiss 是一个用于高效相似度搜索和稠密向量聚类的库。它包含在任意大小的向量集合中搜索算法，
直至可能无法全部放入 RAM 的集合。它还包含用于评估和参数调优的支持代码。Faiss 用 C++ 编写，
带有完整的 Python/numpy 封装。本仓库是 Faiss 在 Mars HTHPCC 平台上的 CPU 路线移植：
上游 C++ 核心与 SWIG Python 绑定原样构建，`import faiss` 与 API 使用方式不变。

> 上游源：[facebookresearch/faiss](https://github.com/facebookresearch/faiss)（MIT 许可证）。
> **Mars 版本**：`faiss1.16.1.hpcc3.10.2.6`——本仓发布版本标识；其余版本线信息见 tags 与
> [AGENTS.md](AGENTS.md)。

## 特性

**支持**（CPU 索引面，与官方 faiss-cpu 1.16.1 对齐）：

- 精确索引：`IndexFlatL2` / `IndexFlatIP` / `IndexBinaryFlat`
- IVF 族：`IndexIVFFlat` / `IndexIVFPQ` / `IndexIVFScalarQuantizer` / `IndexIVFRaBitQ` /
  `IndexIVFFastScan` 系列 / `IndexBinaryIVF` 等 28 类
- 图索引：`IndexHNSWFlat` / `IndexHNSWPQ` / `IndexHNSWSQ` / `IndexHNSWCagra`（CPU）/
  `IndexNSG` 系列等
- 二值族：`IndexBinaryFromFloat` / `IndexBinaryHash` / `IndexBinaryMultiHash` /
  `IndexBinaryHNSW` 等 13 类
- 量化器：`IndexPQ` / `IndexScalarQuantizer`（QT_4/5/6/8bit、QT_fp16）/ `IndexRaBitQ` 族 /
  `IndexResidualQuantizer` 族 / `IndexAdditiveQuantizer` 族
- 新索引面（1.16.1）：`IndexEDEN` / `IndexPiPNN` / `IndexQINCo` / `IndexNNDescent` /
  `IndexLattice` / `IndexFlat1D` / Panorama 系列等
- 组合/工具：`IndexPreTransform` / `IndexIDMap` / `IndexRefine` / `IndexShards` /
  `faiss.index_factory` / `faiss.Kmeans` / `Clustering` / `PCAMatrix` / 序列化
  （`write_index`/`read_index`）/ `faiss.contrib*` 扩展包
- 度量：`METRIC_L2` / `METRIC_INNER_PRODUCT` / `METRIC_L1` / `METRIC_Linf` / `METRIC_Lp` /
  `METRIC_CKBN`
- 运行时 SIMD 动态派发（`FAISS_OPT_LEVEL=dd`：generic/AVX2/AVX-512 系列
  按 CPU 能力运行时分派）；wheel 自足（捆绑 OpenBLAS，`$ORIGIN` 定位）
- 覆盖率明细（索引/API/cuvs 用例级替代矩阵）：[COVERAGE.md](COVERAGE.md)

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md) §7 与 [COVERAGE.md](COVERAGE.md) §3）：

- GPU 索引族（`GpuIndex*`）与 cuVS Cagra（GPU 侧）——CUDA 32-lane warp kernel 面与
  Mars 64-lane warp 架构性不兼容，诚实定界；CPU 索引面为替代主力
- cuvs 特有索引族（VAMANA/SCANN/tiered/ball_cover/composite）无 faiss 对应
- `IndexIVFRaBitQSSD`（磁盘 IVF）未绑定（上游 CPU wheel 同态）
- wheel 为 cp312 版本特定（未启用 abi3）
- C API / demos / benchs / tutorial 不构建（上游 wheel 同态开关）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.16.1 | CPU 全索引面 + dd SIMD 派发 + 自足 wheel |
| `v1.16.1` | 1.16.1 | 同 main（版本分支） |

## 编译

前置条件：Mars HTHPCC 宿主机（Ubuntu 22.04 x86_64，g++ ≥ 11 支持 C++20）、Python 3.12、
离线依赖 wheels（cmake/ninja/swig/numpy 等）与 OpenBLAS 源码树（完整环境与包装目录见
[AGENTS.md](AGENTS.md) §4）。

```bash
taskset -c 0-7 nice -n 10 bash build_mars.sh
```

产物：`faiss-1.16.1+faiss1.16.1.hpcc3.10.2.6-cp312-cp312-manylinux_2_35_x86_64.whl`
（输出目录见脚本日志）。完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python tools/verify_recall.py --json verify_recall.json   # 绝对验证（召回率/精确度）
python tools/oracle_protocol.py gen && python tools/oracle_protocol.py build  # 官方对拍协议
python tools/api_coverage.py dump --out surface.json      # API 面采集
```

测试条件：Mars HTHPCC 宿主机（CPU）、Python 3.12、numpy；官方 oracle 对拍需另装官方
faiss-cpu 参照 wheel 于独立 venv。逐项测试数据见 [AGENTS.md](AGENTS.md) §6 与
[COVERAGE.md](COVERAGE.md) §5。

## 运行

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

- Demo 案例：`demos/`、`tutorial/`（上游示例，树内保留；构建开关关闭，可按
  [AGENTS.md](AGENTS.md) 独立运行 Python 示例）。
- 模型：向量检索库（无模型概念）；典型用例=ANN 搜索/聚类/量化（用法见上游 wiki 与
  `tutorial/`）。
- 算子性能：CPU 索引性能=上游同版本水平（dd 派发按 CPU 能力选 SIMD 路径）；
  覆盖率与验证数据见 [COVERAGE.md](COVERAGE.md)。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作
（上游 bibtex 见 [facebookresearch/faiss](https://github.com/facebookresearch/faiss)
仓库 README）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.