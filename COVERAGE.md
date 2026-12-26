# COVERAGE.md — faiss-mars 覆盖率报告

> 基线：faiss **v1.16.1**（上游 commit 44f29b1）｜ SDK **3.10.2.6** ｜ wheel `faiss-1.16.1+faiss1.16.1.hpcc3.10.2.6-cp312-cp312-manylinux_2_35_x86_64.whl`
> 测量日期：2026-12-23 ｜ 方法：运行时 introspection 对拍 + 静态提取（机器可读产物见 §5，复现命令见 §5.3）
> 定位：cuvs 用例级替代的落地载体（用户决策 2026-12-22：faiss 单独发包 `*-mars`；衔接 `CUVS_ASSESSMENT.md` §3.5 矩阵，见 §4）

## 0. 总览（TL;DR）

| 维度 | 数值 | 参照 |
|---|---|---|
| **API 支持率 vs 官方 faiss-cpu 1.16.1** | **751/751 = 100.0%**（成员级 0 不匹配） | 官方 wheel 运行时 introspection 对拍 |
| API 支持率 vs 上游全集（CPU+GPU） | 751/798 = **94.11%**（缺 47 = GPU 专属面） | 静态提取（§2.2 方法论） |
| **索引覆盖 vs 官方 faiss-cpu wheel** | **108/108 = 100%** | 唯一未绑定类官方 wheel 亦未绑定（§3.3） |
| 索引覆盖 vs 全集（CPU+GPU+cuVS 静态） | 108/141 = 76.6% | GPU/cuVS 面诚实定界（§3.1/§3.2） |
| Track A 绝对验证 | **12/12 PASS**，stderr 0 字节（零 HCR 门禁） | `verify_recall.json` |
| Track B 官方 oracle 对拍 | **4/4 PASS**（flat/ivfflat/hnsw/ivfpq：labels 100% 全等；ivfflat/hnsw/ivfpq 距离逐位一致） | `oracle_compare.json` |

## 1. 索引覆盖率（①）

### 1.1 C++ 头文件索引类清单（`faiss/Index*.h` 静态清点 × Python surface 对拍）

- 静态清点 **109** 个索引类；faiss-mars 绑定并构建 **108** 个（= 官方 faiss-cpu wheel 绑定面 **100%**）。
- 唯一未绑定：`IndexIVFRaBitQSSD`（磁盘 IVF RaBitQ，`FAISS_ENABLE_DISK_IVF=OFF`——上游默认关、需 libaio；**官方 faiss-cpu wheel 同样未绑定**，非 Mars 缺口）。
- 全集口径（CPU 109 + GPU/cuVS 静态 32）：141 个索引/配置类，faiss-mars 覆盖 108（76.6%）；未覆盖面 = GPU 索引族 + cuVS Cagra 族（§3.1/§3.2）。

### 1.2 受支持索引族系（108 类，全清单见 `index_coverage.csv`）

| 族 | 数量 | 代表类（全清单见 CSV） |
|---|---|---|
| Flat | 8 | IndexFlat / IndexFlatL2 / IndexFlatIP / IndexFlatCodes / IndexFlat1D / IndexFlat*Panorama |
| IVF | 28 | IndexIVFFlat / IndexIVFPQ / IndexIVFScalarQuantizer / IndexIVFRaBitQ / IndexIVFFastScan / IndexIVFPQFastScan / IndexIVFSQFastScan / IndexIVFEDEN / IndexBinaryIVF / Index2Layer 等 |
| Binary | 13 | IndexBinaryFlat / IndexBinaryFromFloat / IndexBinaryHash / IndexBinaryMultiHash / IndexBinaryHNSW / IndexBinaryIVF / IndexBinaryIDMap(2) / IndexBinaryShards / IndexBinaryReplicas 等 |
| HNSW | 8 | IndexHNSWFlat / IndexHNSWPQ / IndexHNSWSQ / IndexHNSWRaBitQ / **IndexHNSWCagra**（CPU 侧 Cagra 兼容变体，IndexHNSW.h:296）/ IndexHNSW2Level 等 |
| NSG | 4 | IndexNSG / IndexNSGFlat / IndexNSGPQ / IndexNSGSQ |
| PQ | 3 | IndexPQ / IndexPQFastScan / IndexPQStats |
| RaBitQ | 2 | IndexRaBitQ / IndexRaBitQFastScan |
| SQ | 1 | IndexScalarQuantizer（QT_4/5/6/8bit、QT_fp16） |
| Other（变换/量化器/组合/新索引） | 41 | IndexPreTransform / IndexIDMap(2) / IndexRefine(Flat) / IndexShards(IVF) / IndexLSH / IndexLattice / IndexNNDescent(Flat) / IndexPiPNN(Flat/SQ) / IndexQINCo / IndexEDEN / IndexNeuralNetCodec / IndexResidualQuantizer 族 / IndexRowwiseMinMax(FP16) / IndexLocalSearchQuantizer 族 / IndexSplitVectors / IndexRandom / IndexProxy 等 |

faiss 1.16.1 新增面（相对旧版本线）亦全部在列：EDEN / PiPNN / QINCo / NNDescent / Lattice /
Panorama 系列 / RaBitQ 系列 / HNSW2Level / IndexFlat1D 等。

### 1.3 GPU 索引族（CPU 包不构建——定界见 §3.1；GPU 源码自建路线见 [mars/GPU.md](mars/GPU.md)）

GpuIndexFlat / GpuIndexIVFFlat / GpuIndexIVFPQ / GpuIndexIVFScalarQuantizer / GpuIndexBinaryFlat
（+ cuVS 变体 GpuIndexCagra / GpuIndexBinaryCagra）及其 Config 类、GpuResources /
StandardGpuResources / GpuAutoTune / GpuCloner / GpuDistance / GpuIcmEncoder / Dataset 等
——共 47 个上游全集独有名字（§2.2）。

## 2. API 覆盖率（②）

### 2.1 支持率

| 参照面 | 参照总数 | faiss-mars 覆盖 | 支持率 | 产物 |
|---|---|---|---|---|
| 官方 faiss-cpu 1.16.1（abi3 wheel，运行时 introspection） | 751 | 751 | **100.0%** | `api_coverage.csv` / `api_coverage.json` |
| 上游全集（CPU 运行时 751 + GPU 静态提取新增 47） | 798 | 751 | **94.11%** | `api_coverage_vs_full.csv` / `api_coverage_vs_full.json` |

- 公开 API 口径：`dir(faiss)` 非下划线名字（类/函数/模块/常量），含 `faiss.contrib*` 子包
  （contrib.torch 需 torch——可选依赖，两侧同态；e_means/optimal_kmeans 纯 Python）。
- **成员级对拍**：751 个匹配名字的类成员（方法/属性）集合 **0 个类不匹配**——绑定层零改动
  （swigfaiss.swig 原样，SWIG 4.5.1 重生成），API 面与官方逐名一致。
- 缺失 47 名 = GPU 专属面（§3.1），无 CPU 面缺失、无多余名字（extra=0）。

### 2.2 方法论

1. **faiss-mars surface**：测试 venv 内 `import faiss` 后运行时 introspection
   （`tools/api_coverage.py dump`）——绑定产物的真实暴露面。
2. **官方参照 surface**：官方 faiss-cpu 1.16.1 wheel 装独立 venv，同法 dump——**同版本官方 CPU
   构建的真实暴露面**（替代目标的直接参照）。
3. **上游全集**：CPU 面（同上 751）∪ GPU 面（`tools/api_coverage.py extract-gpu-static`：
   解析 `faiss/python/swigfaiss.swig` GPU_WRAPPER 块的 17 个 `%include <faiss/gpu/*.h>`，
   提取头文件顶层 struct/class——52 名，其中 47 名为 CPU 面未含；cuVS 专属 11 名单列）。
   *静态提取局限*：含头文件前向声明/上下文同名类（已与 CPU 面去重）；faiss-gpu wheel
   （138.8 MB）因网络超时未获取，未做 wheel 级交叉验证——如后续获得可一步复核
   （解包其 swigfaiss.py → `extract-swigpy` 同口径对比）。
4. 机器可读：全部 surface JSON + 逐名 CSV（status: match/missing_in_mars/extra_in_mars）。

## 3. 不支持清单（③）

| # | 不支持项 | 原因 | 替代路径 |
|---|---|---|---|
| 3.1 | **GPU 索引族**（GpuIndexFlat/IVFFlat/IVFPQ/IVFScalarQuantizer/BinaryFlat + GpuResources/AutoTune/Cloner/Distance/IcmEncoder/Dataset 等 47 名） | faiss/gpu = CUDA 32-lane warp kernel 面（79 个 .cu + 69 .cuh，76 处内联 asm/PTX 引用，5 文件用 warp shuffle/ballot，17 文件依赖 cub/thrust，GpuOptimalKMeans 用 cooperative kernel）；Mars 64-lane warp + cu-bridge 无 PTX 指令级翻译 + htcc asm 仅 32 位整型 → **架构性不兼容，直接翻译死路，重写=项目级工作量**（诚实定界，非本工程范围） | CPU 索引面（本包主力，oracle 实证语义等价）；GPU 加速面 = hcFaiss 厂商包路线（**已获取并真机验证**，见 §3.1.1）+ **GPU 源码自建路线**（激活上游自带可移植路径；已发布，**Flat/IVFFlat/IVFPQ/IVFSQ 四族真卡对拍 PASS** 2026-12-26，见 [mars/GPU.md](mars/GPU.md)；四态清单双 wheel 重定界为后续项） |
| 3.2 | **cuVS Cagra 族**（GpuIndexCagra / IndexHNSWCagra(GPU 侧) / CuvsCagra / IndexBinaryCagra / IVFPQ*Build/SearchCagraConfig / AllNeighborsCagraConfig / SearchParametersCagra 等 11 名，faiss-gpu-cuVS 变体专属） | 依赖 cuVS 栈；cuvs 移植定论=暂缓（CUVS_ASSESSMENT：CAGRA 族图引擎死路/暂缓，rmm/raft/cuda-bindings 三层前置） | **CPU 侧 `IndexHNSWCagra`（faiss 1.16.1 自带，本包已支持）** 承载 HNSW/Cagra 用例；其余 cuvs 特有索引（VAMANA/NN-Descent/SCANN/tiered 等）无 faiss 对应（§4） |
| 3.3 | `IndexIVFRaBitQSSD`（磁盘 IVF RaBitQ） | `FAISS_ENABLE_DISK_IVF=OFF`（上游默认；需 libaio；Linux-only）——**官方 faiss-cpu wheel 亦未绑定**，与上游 CPU 发行一致 | 内存版 `IndexIVFRaBitQ` / `IndexRaBitQ`（本包已支持） |
| 3.4 | MKL 后端路径 | `FAISS_ENABLE_MKL=OFF`（构建环境无 MKL） | OpenBLAS v0.3.34（HASWELL 基线，捆绑入 wheel；oracle 对拍实证语义等价） |
| 3.5 | C API（`c_api/`） | `FAISS_ENABLE_C_API=OFF`（上游 wheel 不含；Python 面不受影响） | Python SWIG 面（本包主体）；如需 C API 可开选项重建（未验证） |
| 3.6 | `faiss_example_external_module` | 上游教程用外部扩展示例模块，上游 wheel 亦不安装 | 无（示例性质，`faiss/python/faiss_example_external_module.swig` 在树内可自构建） |
| 3.7 | **abi3 / 多 Python 版本** | 本包为 cp312 版本特定 wheel（生态 Python=3.12）；官方 wheel 为 cp310-abi3 | 其他 Python 版本需重建（CMake 已留 SKBUILD_SABI_VERSION 路径，未启用） |
| 3.8 | Metal / SVS / ROCm 后端 | Metal=Apple 专属；SVS=Intel 专属运行时（上游默认 OFF）；ROCm=AMD GPU（上游默认 OFF） | 无（平台外） |
| 3.9 | contrib.torch 运行时 | 可选依赖 torch（与上游同态；faiss 核心不依赖） | 装 torch 即启用（contrib 模块按需 import） |
| 3.10 | 自定义 metric UDF（cuvs 对照） | faiss 无 cuvs 式 NVRTC 自定义距离 UDF 面 | METRIC_L2/IP/L1/Linf/Lp/CKBN 标准度量 + `Index` 子类自定义（C++/SWIG 扩展面在树内） |

### 3.1.1 hcFaiss 厂商 GPU 包验证（2026-12-25 真机）

厂商独立发布包 `hpcc-hcfaiss-1.10.0+b3.10.1.0`（deb/rpm/**Python wheel** 三形态，
`faiss-1.10.0+hpcc3.10.1.11` wheel 283 MB；`_swigfaiss.so` 201 MB 链接 Mars 运行时
libhcruntime/libhcblas/libhtomp/libhtkw + `wcuda*` 兼容层，依赖从 `/opt/hpcc` 解析——
SDK 3.10.2.6 兼容其 3.10.1.11 构建）。隔离 venv（`~/venv-faiss-gpu`，numpy<2）离线安装
+ 导入 OK。**GPU 能力面映射**（`StandardGpuResources` + `index_cpu_to_gpu` + CPU 对拍）：

| 索引 | GPU 支持 | 结果对拍 |
|---|---|---|
| IndexFlatL2（GpuIndexFlat） | ✅ | D/I 与 CPU 逐位一致 |
| IndexIVFFlat | ✅ | D/I 一致 |
| IndexIVFPQ | ✅ | D/I 一致 |
| IndexIVFScalarQuantizer | ✅ | D/I 一致 |
| IndexHNSWFlat | ❌ 无 GPU clone | `ToGpuCloner::clone_Index` 错误（faiss GPU 模块无 HNSW 实现，与上游一致） |
| IndexScalarQuantizer（独立） | ❌ 无 GPU clone | 同上（IVFSQ 复合形态可用） |

**GPU PASS 4/6**；GPU 跑后释放复核（ht-smi no process）。

**选型口径**（双形态并存）：

| 维度 | hcFaiss 厂商 GPU 包 | faiss-mars（本包，CPU） |
|---|---|---|
| 版本 | faiss **1.10.0** | faiss **1.16.1**（更新） |
| GPU 加速 | ✅（Flat/IVFFlat/IVFPQ/IVFSQ） | ❌（CPU-only，本包定位） |
| HNSW | ❌（无 GPU clone） | ✅（CPU `IndexHNSWFlat/HNSWCagra`，召回 0.9910） |
| 源码改动 | 二进制包（不可改） | 零源码语义改动（可审计/可重建） |
| 适用 | GPU 加速优先、Flat/IVF/PQ 族 | 最新版本、HNSW/Cagra、CPU、可重建审计 |

**结论**：GPU 加速场景选厂商包（1.10.0，Flat/IVF/PQ/SQ 族 GPU）；最新版本 / HNSW/Cagra /
可重建审计场景选 faiss-mars（1.16.1 CPU）。两者版本代差（1.10.0 vs 1.16.1）为现况约束。

## 4. cuvs 替代矩阵衔接（④）

`CUVS_ASSESSMENT.md` §3.5 定论「hcFaiss 用例级替代为主，cuvs 移植暂缓」；hcFaiss 不在 SDK
安装内（独立发布包，渠道待确认）。**faiss-mars = 该替代路线的上游源码落地载体**（用户决策
2026-12-22：faiss 单独发包 `*-mars`）。矩阵按 faiss-mars 实际交付面（CPU）重锚：

| cuvs 用例 | faiss-mars 对应（CPU） | 判定 | 实证 |
|---|---|---|---|
| brute_force（精确 kNN） | IndexFlatL2 / IndexFlatIP | ✅ 全覆盖（CPU 级；无 GPU 加速） | Track A 精确对拍 PASS（rel err ~3e-7） |
| ivf_flat | IndexIVFFlat | ✅ | Track A 全扫描==精确 PASS；聚类召回 1.0000；oracle 逐位一致 |
| ivf_pq | IndexIVFPQ | ✅ | oracle labels 100% 全等（距离逐位一致） |
| ivf_sq | IndexIVFScalarQuantizer | ✅（1.16.1 在列——修正旧矩阵按 hcFaiss 手册的存疑项） | surface 实证 |
| hnsw | IndexHNSWFlat / IndexHNSWPQ / IndexHNSWSQ / **IndexHNSWCagra**（CPU） | ✅ 用例级（CPU 性能；faiss GPU 索引族不含 HNSW——与旧矩阵一致） | Track A 聚类召回 0.9910（=官方 wheel 对照值）；oracle 逐位一致 |
| ivf_binary | IndexBinaryFlat / IndexBinaryIVF / IndexBinaryFromFloat | ✅ 用例级 | Track A 排序距离多重集全等 PASS |
| kmeans（cluster） | faiss.Kmeans / Clustering | ✅ 用例级 | Track A sanity PASS（assignment==最近质心） |
| pca | PCAMatrix | ✅ | surface 实证 |
| quantize(pq/scalar/binary/**rabitq**) | IndexPQ / IndexScalarQuantizer / IndexBinaryFromFloat / **IndexRaBitQ 族** | ✅（**修正旧矩阵「rabitq 无对应」**——faiss 1.16.1 含 RaBitQ 全族：IndexRaBitQ/IndexIVFRaBitQ/IndexRaBitQFastScan/IndexIVFRaBitQFastScan/IndexHNSWRaBitQ）；bbq 无对应 ◐ | surface 实证 |
| distance（L2/IP/cosine 标准度量） | METRIC_L2/IP/L1/Linf/Lp/CKBN（cosine=归一化+IP/L2） | ✅ 标准度量；自定义 metric UDF 无对应（§3.10） | Track A IP 精确对拍 PASS |
| select_k / refine / knn_merge_parts | faiss 内部等价物（top-k 选择 / IndexRefine 等） | ◐ 用例级 | IndexRefine 在 surface |
| **cagra / vamana / nn_descent / scann / tiered_index / all_neighbors / ball_cover / composite / gpipnn** | Cagra 用例→IndexHNSWCagra（CPU）；其余**无对应** | ◐/❌ cuvs 特有图/新型索引族（NNDescent/PiPNN faiss 有 CPU 对应：IndexNNDescent/IndexPiPNN 在列；VAMANA/SCANN/tiered/ball_cover/composite 无） | surface 实证 |
| mg 多卡 | ❌（CPU 单设备；GPU 面定界 §3.1） | ❌ | — |

**定位结论**：faiss-mars 以 **CPU 索引面 100% 对齐官方 faiss-cpu** 覆盖 cuvs 核心 ANN 用例
（Flat/IVF/PQ/SQ/HNSW/二值/kmeans/PCA/标准度量），是「用例级替代」的可验证落地；GPU 加速面
与 cuVS 特有图索引族为诚实缺口（§3.1/§3.2），替代 GPU 加速场景需 hcFaiss 厂商包路线。

## 5. 测量数据与产物

### 5.1 验证数据（Track A — `verify_recall.json`，seed=1234/5678，N=20000×64）

| 检查 | 结果 | 数值 |
|---|---|---|
| IndexFlatL2 精确 | PASS | labels 全等；rel dist err 3.61e-07 |
| IndexFlatIP 精确（原始点积降序） | PASS | labels 全等；rel dist err 2.85e-07 |
| IndexBinaryFlat（排序距离多重集） | PASS | 距离逐位一致（整数平局下 labels 序为实现定义） |
| IndexIVFFlat 机制门禁 | PASS | 全扫描（nprobe=100）labels==精确 Flat |
| IndexHNSWFlat efSearch 单调性 | PASS | recall(64) ≤ recall(256) |
| 序列化 round-trip | PASS | write/read 后搜索结果一致 |
| kmeans sanity | PASS | 质心有限；assignment==最近质心 |
| IndexIVFFlat 聚类召回@10 | PASS | **1.0000**（nprobe=16/100，阈值 0.80） |
| IndexHNSWFlat 聚类召回@10 | PASS | **0.9910**（efSearch=64，阈值 0.90；=官方 wheel 对照值） |
| IndexScalarQuantizer(fp16) 聚类召回@10 | PASS | **0.9440**（阈值 0.85） |
| index_factory("IVF100,Flat") 聚类召回@10 | PASS | **1.0000**（阈值 0.80） |
| IndexIVFPQ 聚类召回@10 | MEASURED | 0.0000（无门禁：紧聚类簇内间隙 < PQ 近似误差；**官方 wheel 同工作负载对照=0.0000 完全一致**——工作负载特性非缺陷；语义等价由 oracle 覆盖） |
| stderr 零 HCR 门禁 | PASS | stderr = 0 字节 |

各向同性高斯数据（IVF 最坏情况）对照实验：nprobe=16/100 召回 0.005（mars）——**官方 wheel
独立训练同参数召回 0.0040，且官方搜索 mars 训练索引召回 0.0040**（三方一致→低召回=工作负载
特性，非构建缺陷；故召回门禁设在聚类数据上）。

### 5.2 Oracle 对拍（Track B — `oracle_compare.json`，seed=4321，共享数据+索引文件）

| 索引 | labels 全等 | 距离 | 判定 |
|---|---|---|---|
| IndexFlatL2 | 100% | rel err 3.68e-07（捆绑 OpenBLAS 0.3.34 vs 官方 0.3.15 GEMM 累加序差） | PASS |
| IndexIVFFlat | 100% | **0.0（逐位一致）** | PASS |
| IndexHNSWFlat | 100% | **0.0（逐位一致）** | PASS |
| IndexIVFPQ | 100% | **0.0（逐位一致）** | PASS |

协议：mars 侧建/训索引+搜索 → 索引文件交官方 venv 加载搜索（nprobe/efSearch 两侧显式一致；
搜索时参数非序列化项）→ 逐 query 对拍。faiss-mars 与官方 faiss-cpu 1.16.1 **语义等价（实证）**。

### 5.3 机器可读产物与复现

全部产物已入树 [`coverage/`](coverage/)（本表文件名列即该目录内文件名）：

| 产物 | 内容 |
|---|---|
| `api_coverage.csv` / `api_coverage.json` | vs 官方 faiss-cpu：751 名逐名状态 + 支持率 100.0% + 成员级对拍 |
| `api_coverage_vs_full.csv` / `api_coverage_vs_full.json` | vs 上游全集（798）：支持率 94.11% + 缺失 47 名清单 |
| `index_coverage.csv` | 141 索引/配置类逐行：family / in_cpp_headers / cpu_built_mars / in_official / in_upstream_full / status |
| `surface_mars.json` / `surface_official.json` / `surface_gpu_static.json` / `surface_upstream_full.json` | 各面 introspection/提取原始数据 |
| `verify_recall.json` / `oracle_compare.json` | Track A/B 结果 |

复现（真机，测试 venv 内）：

```bash
python tools/verify_recall.py --json verify_recall.json          # Track A
python tools/oracle_protocol.py gen|build|search|compare         # Track B（需官方参照 venv）
python tools/api_coverage.py dump --out surface.json             # surface 采集
python tools/api_coverage.py diff --mars ... --ref ... --csv ... --json ...
python tools/api_coverage.py indexes --mars ... --official ... --upstream-full ... --cpp-dir faiss --csv ...
```

## 6. 已知限制汇总（调用方须知）

1. **CPU-only**：GPU 索引族在 CPU 包不构建（§3.1；GPU 源码自建路线见 [mars/GPU.md](mars/GPU.md)）；性能=CPU 级（dd 运行时 SIMD dispatch，x86_64 通用）。
2. **cp312-only** wheel（§3.7）。
3. BLAS=OpenBLAS 0.3.34（HASWELL 基线，捆绑入 wheel，$ORIGIN 定位）；非 MKL（§3.4）。
4. IndexIVFPQ 召回对数据分布敏感（§5.1 MEASURED 项）——PQ 参数调优属使用方职责。
5. cuvs 特有图索引族（VAMANA/SCANN/tiered/ball_cover/composite）无 faiss 对应（§4）。
6. contrib.torch 需 torch（§3.9）；contrib.e_means/optimal_kmeans 部分模块需 torch/triton。