# KNOWN-ISSUES — 已知问题与规避

> 格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 「不支持项」（能力缺口）见 `mars/reports/` 四态清单，与本文件分开。

## KI-01 GCC < 12 无 `-mavx512fp16`（构建期）

- **现象**：dd 全量构建在 SPR per-file flags 处报 unknown argument。
- **根因**：上游 dd 块硬编码 `-mavx512fp16`；GCC 11.4 不识别（GCC 12+ 才有）。
- **规避**：`check_cxx_compiler_flag` 守护剥离（PORT-DIFF §1）；SPR SQ kernel
  实证零 FP16 内禀，语义不变。
- **影响版本**：1.16.1（已修复入树）。**上游缺陷**：是（可回馈上游）。
- **状态**：已规避（2026-12-23 复核通过）。

## KI-02 各向同性高斯数据 IVF 召回极低（工作负载特性，非缺陷）

- **现象**：nprobe=16/nlist=100 召回 ~0.005。
- **根因**：各向同性高斯 = IVF 粗量化最坏情况；官方 wheel 对照实验三方一致
  （mars 训练/mars 搜索/官方搜索同值）。
- **规避**：召回门禁设在聚类数据（mixture-of-gaussians）；IVF 机制门禁用
  全扫描==精确（nprobe=nlist）。
- **影响版本**：1.16.1。**上游缺陷**：否。**状态**：已定性（使用方调优职责）。

## KI-03 IVFPQ 紧聚类召回可为 0（工作负载特性，非缺陷）

- **现象**：紧聚类数据上 recall@10=0.0000（PERF.md 基准 0.0439 同理）。
- **根因**：簇内 top-k 间隙 < PQ 近似误差；官方 wheel 同工作负载对照同值。
- **规避**：MEASURED 无门禁；语义等价由 oracle 覆盖；使用方调 nprobe/m。
- **影响版本**：1.16.1。**上游缺陷**：否。**状态**：已定性。

## KI-04 OpenBLAS 版本差致 Flat 距离 rel err ~3.7e-7（oracle 对拍）

- **现象**：Track B flat 索引距离 rel err 3.7e-7（其余索引逐位一致）。
- **根因**：捆绑 OpenBLAS 0.3.34 vs 官方 wheel 0.3.15 的 GEMM 累加序差。
- **规避**：门禁阈值 rel < 1e-4；labels 100% 全等不受影响。
- **影响版本**：1.16.1。**上游缺陷**：否。**状态**：已定性（语义等价实证）。

## KI-05 `supported_simd_levels` 是 SWIG property（测试脚本坑）

- **现象**：`int(faiss.SIMDConfig.supported_simd_levels)` 报
  `TypeError: ... not 'property'`。
- **根因**：SWIG 将静态数据成员包装为 property 对象，不能直接取值。
- **规避**：用 `is_simd_level_available()` 逐层查询（本仓测试脚本采用）；或
  `property.__get__`。
- **影响版本**：1.16.1。**上游缺陷**：否（SWIG 包装行为）。
- **状态**：已规避（test_dd_dispatch.py）。

## KI-06 nprobe/efSearch 不序列化（API 使用坑）

- **现象**：read_index 后搜索行为回到默认参数。
- **根因**：faiss 设计——搜索时参数不属于索引持久化状态。
- **规避**：加载索引后显式重设 nprobe/efSearch（验证脚本与文档均已注明）。
- **影响版本**：1.16.1（上游固有行为）。**上游缺陷**：否。
- **状态**：已规避（文档化）。

## KI-07 optimal_kmeans GPU 硬件级不支持（shared memory 容量）

- **现象**：`faiss.contrib.optimal_kmeans` 的 `version="GPU"` 在构造
  `GpuOptimalKMeansCombiner` 时抛错：`gpu_optimal_kmeans_supported(device)` 失败。
- **根因**：optimal_kmeans 的 GPU kernel 设计上需要 **87040 字节 (~85KB)
  shared memory / block** 且 compute capability ≥ 8.0（NVIDIA sm_80+ 可配
  100–228KB）；Mars htcore 每 block shared memory **< 85KB** → 构造函数硬件
  门禁直接拒绝，kernel 无法启动。
- **规避**：optimal_kmeans 在 Mars GPU **不使用**（硬件能力限制，非代码缺陷）；
  CPU 参照路径（`version="py"` / `"C"`）正常可用。模块在 Mars 上**可完整编译**
  （warp-64 + cooperative_groups 适配 + min3 标量替代 + cp.async 可移植化），
  仅运行期受 shared memory 容量硬件门禁。降 smem 需求需重写 kernel = 项目级。
- **影响版本**：1.16.1（optimal_kmeans 为 1.16.x 新增模块）。
  **上游缺陷**：否（硬件能力差异）。**状态**：已定界（硬件级不支持）。

## KI-08 结构化数据 PQ 距离平局 → top-k 成员选取实现相关（GPU vs CPU）

- **现象**：平滑/结构化数据（sin 滑窗向量，d=32/nbase=5000/nlist=16/k=5）上
  GpuIndexIVFPQ vs CPU IndexIVFPQ：距离全一致（`maxdist_err=3.8e-6`、dist_mismatch=0）
  但有序标签 46% 不匹配（46/100）、邻居**集合** 13/20 查询不同。
- **根因**：PQ 压缩（m=8×8bit）使平局组内不同向量的量化距离**精确相等**；CPU/GPU
  列表扫描顺序不同 → 平局组内 top-k 代表选取不同。诊断实证：全部不匹配 rank 均为
  精确平局（tied_rank_mismatch=46/46，两侧同 rank 距离相等；query 0 五邻 PQ 距离
  全 = 31.1728）。**非计算错误**——随机数据下严格有序门禁 PASS（maxdist 7.2e-7 /
  0 不匹配，1.16.1/1.10.0 双版本一致）。
- **规避/口径**：IVFPQ 验证用随机数据（严格有序标签门禁）；结构化数据场景仅断言
  距离门禁。faiss 近似索引语义：平局内 top-k 排序/成员选取无跨实现一致性保证
  （IVFSQ QT_8bit 距离空间细、结构化数据亦无平局——有序门禁 PASS 不受影响）。
- **影响版本**：1.16.1 / 1.10.0（GPU 路线）。**上游缺陷**：否（算法语义，非平台缺陷）。
- **状态**：已定性（2026-12-26，平局诊断 `mars/tests/gpu/gpu_ivf_pqdiag_test.cpp`）。

## 初判不支持（待深挖）登记

（无——GPU 索引族原「架构性定界不支持」已经源码自建路线突破：Flat/IVFFlat/IVFPQ/IVFSQ
四族真卡对拍 PASS（见 `mars/GPU.md`）；HNSW / 独立 SQ / cuVS 族仍不支持。四态清单的
双 wheel（CPU/GPU）重定界为后续项，见 COVERAGE.md §3.1 注记。）