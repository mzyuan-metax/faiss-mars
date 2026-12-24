# ops-coverage — 索引/算法面覆盖率清单（四态）

> 覆盖类别：算子（索引/搜索算法面）。faiss-mars 为相似度搜索库——本清单按
> **索引类型族**与**算法面**逐项登记。
> 口径：vs 官方 faiss-cpu 1.16.1 wheel 绑定面（替代目标的直接参照）。
> 测量日期：2026-12-23（复核 2026-12-25）｜产物：`coverage/index_coverage.csv`、
> `coverage/verify_recall.json`、`coverage/oracle_compare.json`。
> 复现：`bash mars/tests/run_all.sh`（步骤 track_a / indexes）。

## 总览

| 口径 | 支持 | 不支持 | 覆盖率 |
|---|---|---|---|
| vs 官方 faiss-cpu 1.16.1（108 索引类） | **108 ✅** | 0 | **100%**（(支持+转支持)/总数；转支持=0） |
| vs 上游全集（CPU 109 + GPU/cuVS 静态 32 = 141） | 108 ✅ | 33 ❌ | 76.6% |

## 支持清单（✅ 108 类，逐族）

| 族 | 数量 | 代表类（全清单见 `coverage/index_coverage.csv`） | 验证方式/结果 |
|---|---|---|---|
| Flat | 8 | IndexFlat / IndexFlatL2 / IndexFlatIP / IndexFlatCodes / IndexFlat1D / IndexFlat*Panorama | Track A 精确对拍 PASS（rel err ~3e-7）；oracle labels 100% 全等 |
| IVF | 28 | IndexIVFFlat / IndexIVFPQ / IndexIVFScalarQuantizer / IndexIVFRaBitQ / IndexIVFFastScan / IndexIVFPQFastScan / IndexIVFSQFastScan / IndexIVFEDEN / IndexBinaryIVF / Index2Layer 等 | 全扫描==精确 PASS；聚类召回 1.0000；oracle 距离逐位一致 |
| Binary | 13 | IndexBinaryFlat / IndexBinaryFromFloat / IndexBinaryHash / IndexBinaryMultiHash / IndexBinaryHNSW / IndexBinaryIVF / IndexBinaryIDMap(2) / IndexBinaryShards / IndexBinaryReplicas 等 | 排序距离多重集全等 PASS |
| HNSW | 8 | IndexHNSWFlat / IndexHNSWPQ / IndexHNSWSQ / IndexHNSWRaBitQ / IndexHNSWCagra（CPU）/ IndexHNSW2Level 等 | efSearch 单调 PASS；聚类召回 0.9910（=官方对照值）；oracle 逐位一致 |
| NSG | 4 | IndexNSG / IndexNSGFlat / IndexNSGPQ / IndexNSGSQ | surface 实证（绑定+构建） |
| PQ | 3 | IndexPQ / IndexPQFastScan / IndexPQStats | oracle IVFPQ labels 100% 全等、距离逐位一致 |
| RaBitQ | 2 | IndexRaBitQ / IndexRaBitQFastScan | surface 实证 |
| SQ | 1 | IndexScalarQuantizer（QT_4/5/6/8bit、QT_fp16） | 聚类召回（fp16）0.9440 PASS |
| Other（变换/量化器/组合/新索引） | 41 | IndexPreTransform / IndexIDMap(2) / IndexRefine(Flat) / IndexShards(IVF) / IndexLSH / IndexLattice / IndexNNDescent(Flat) / IndexPiPNN(Flat/SQ) / IndexQINCo / IndexEDEN / IndexNeuralNetCodec / IndexResidualQuantizer 族 / IndexRowwiseMinMax(FP16) / IndexLocalSearchQuantizer 族 / IndexSplitVectors / IndexRandom / IndexProxy 等 | surface 实证；factory 召回 1.0000 PASS |

**算法面（非索引类）**——全部支持 ✅：

| 算法面 | 项 | 验证 |
|---|---|---|
| 度量 | METRIC_L2 / METRIC_INNER_PRODUCT / METRIC_L1 / METRIC_Linf / METRIC_Lp / METRIC_CKBN | Track A IP/L2 精确对拍 PASS |
| 聚类 | faiss.Kmeans / Clustering / e_means（contrib） | kmeans sanity PASS（assignment==最近质心） |
| 量化器 | IndexPQ / IndexScalarQuantizer / IndexRaBitQ 族 / IndexResidualQuantizer 族 / IndexAdditiveQuantizer 族 | surface + oracle |
| 变换 | PCAMatrix / IndexPreTransform / RandomRotationMatrix 等 | surface 实证 |
| 序列化 | write_index / read_index | round-trip PASS |
| SIMD 派发 | dd 运行时五级分派（generic/AVX2/AVX512/VPOPCNT/SPR） | test_dd_dispatch.py 7/7 PASS（本机 SPR 级；AVX2 降级回退精确） |

## 不支持清单（❌，原因具体）

| 项 | 数量 | 不支持原因 | 替代路径 |
|---|---|---|---|
| GPU 索引族（GpuIndexFlat/IVFFlat/IVFPQ/IVFScalarQuantizer/BinaryFlat + Config + GpuResources/AutoTune/Cloner/Distance/IcmEncoder/Dataset 等） | 32（全集口径） | faiss/gpu = CUDA 32-lane warp kernel 面（79 .cu + 76 处 asm/PTX）与 Mars 64-lane warp + cu-bridge 无 PTX 指令级翻译**架构性不兼容**；重写=项目级工作量（诚实定界，非初判待深挖） | CPU 索引面（本包主力，oracle 实证语义等价）；GPU 加速=hcFaiss 厂商包路线（渠道待确认） |
| cuVS 特有索引（VAMANA/SCANN/tiered/ball_cover/composite 等） | （含于上 32） | 依赖 cuVS 栈；cuvs 移植定论=暂缓（CAGRA 族图引擎死路，rmm/raft/cuda-bindings 三层前置） | Cagra 用例→IndexHNSWCagra（CPU，已支持）；其余无 faiss 对应 |
| IndexIVFRaBitQSSD（磁盘 IVF RaBitQ） | 1 | `FAISS_ENABLE_DISK_IVF=OFF`（上游默认；需 libaio）——**官方 faiss-cpu wheel 亦未绑定**，与上游 CPU 发行一致 | 内存版 IndexIVFRaBitQ / IndexRaBitQ（已支持） |

## 初判不支持（⏳ 待深挖）

（无。）

## 转支持（⬆️）

（无——GPU 面为架构性定界「不支持」，不走转支持通道；若未来 hcFaiss 渠道
落地或上游出现 CPU 可译路径，按 §5A 流程登记。）

## 覆盖率计算

- vs 官方面：(108 + 0) / (108 + 0 + 0) = **100%**。
- vs 全集：(108 + 0) / (108 + 0 + 33) = **76.6%**（未覆盖面=GPU/cuVS 诚实定界）。
- 初判不支持不计入分母（当前为 0）。