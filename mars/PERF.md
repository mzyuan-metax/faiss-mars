# PERF.md — faiss-mars 性能基准与优化台账

## 对照口径说明（CPU 路线）

faiss-mars 是 **CPU 路线**相似度搜索库（`FAISS_ENABLE_GPU=OFF`，g++ 直编，
dd 运行时 SIMD dispatch + 捆绑 OpenBLAS）。Mars SDK 自带算子库（hcBLAS/hcDNN 等）
为 GPU 细粒度算子面，与本项目的「完整相似度搜索库」交付物**无同口径对照项**——
故本台账按规范记录**绝对值 + 完整测试条件**（索引类型/规模/参数/线程数/核绑定），
不与跨口径数字（上游官方硬件、GPU 路线）做对比。

**基线不是上限**：下列数值为「功能正确性达标 + 广谱可运行」口径下的绝对性能，
不是平台性能终点。优化空间评估见文末台账。

## 测试条件（2026-12-25 实测）

| 项 | 值 |
|---|---|
| 宿主机 | Intel Xeon Platinum 8462Y+（Sapphire Rapids，128 核，2 TB RAM） |
| SDK / 栈 | HTHPCC 3.10.2.6（CPU 路线仅用于版本探测；计算面纯 x86_64） |
| 编译 | g++ 11.4 + `FAISS_OPT_LEVEL=dd` + OpenBLAS 0.3.34（TARGET=HASWELL，OpenMP） |
| 运行时分派 | dd 运行时检测 → **AVX512_SPR** 层（`SIMDConfig.get_level_name()` 实证） |
| 核绑定 | `taskset -c 0-7`（8 核）+ `nice -n 10`（共享机纪律）；`faiss.omp_set_num_threads(8)` |
| 工作负载 | nbase=100,000 × d=128，nq=1,000，k=10；mixture-of-gaussians（64 簇）聚类数据；seed=20261225 |
| 数据文件 | `benchmarks/results/bench_search_20261225.json`（原始结果，复现：`python mars/benchmarks/bench_search.py --out ...`） |

## 实测绝对值（搜索吞吐，8 线程 / 8 核绑定）

| 索引 | 参数 | add (s) | train (s) | 最佳 QPS | 平均延迟 (ms) | recall@10 vs 精确 |
|---|---|---|---|---|---|---|
| IndexFlatL2（精确） | — | 0.03 | — | 2,984 | 0.361 | 1.0（基准真值） |
| IndexIVFFlat | nlist=1024, nprobe=16 | 3.37 | 23.2 | 28,911 | 0.054 | 0.9626 |
| IndexHNSWFlat | M=32, efC=200, efS=64 | 35.6 | — | 10,540 | 0.142 | 0.9597 |
| IndexIVFPQ | nlist=1024, m=16, 8bit, nprobe=16 | 3.85 | 4.7 | 25,966 | 0.055 | 0.0439* |

\* IVFPQ 低召回 = 紧聚类工作负载特性（簇内 top-k 间隙 < PQ 近似误差）——官方
faiss-cpu 1.16.1 同工作负载对照同值（COVERAGE.md §5.1），非构建缺陷；放宽
nprobe/增大 m 可提升（使用方调优职责）。

样本案例（`samples/ann_search/`，nbase=50,000 × d=128）：FlatL2 精确 38,250 QPS、
IVFFlat(nlist=256,nprobe=16) 126,038 QPS @ recall 0.9986、HNSW(M=32,efS=64)
167,205 QPS @ recall 0.9859——小规模下近似索引吞吐优势更明显（原始数据
`samples/ann_search/results.json`）。

## 优化台账（平台特性维度）

| 优化项 | 依托平台特性 | 状态 | 结论 |
|---|---|---|---|
| dd 运行时 SIMD dispatch | x86 CPU 能力探测（generic/AVX2/AVX512/VPOPCNT/SPR 五级编译入单库，运行时选级） | ✅ 已内建（上游机制，构建启用） | 本机（SPR）分派至 AVX512_SPR 级——CPU 路线的最优 SIMD 路径已生效；`mars/tests/test_dd_dispatch.py` 实证（含 AVX2 降级回退精确性） |
| OpenBLAS TARGET 调优 | 编译器选项（HASWELL 广谱基线 → 本机微架构基线） | ⏳ 候选，未实施 | 当前 HASWELL 基线保广谱可运行（wheel 跨机分发）；若放弃广谱约束可按本机（SPR）重建 TARGET 提升训练/Flat GEMM 路径——收益面限于 kmeans/训练与 Flat 扫描，ANN 搜索主路径为 faiss 自有 SIMD kernel，收益有限。**回退条件**：wheel 需跨微架构分发时回 HASWELL |
| GPU 加速面 | Mars GPU / hcFaiss 厂商包 | ❌ 定界外 | GPU 索引族与 Mars 64-lane warp 架构性不兼容（COVERAGE.md §3.1）；GPU 加速场景走 hcFaiss 厂商包路线（渠道待确认），不在本包优化范围 |

**结论**：CPU 路线的性能面已由上游 dd 机制 + 本机最优分派覆盖；无进一步的
平台特性优化空间判断依据（warp64/htcore MMA/HCCL/VMM 等特性不作用于纯 CPU
计算面）。OpenBLAS TARGET 为唯一候选项，因广谱分发约束暂不实施（上表）。