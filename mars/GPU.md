# faiss-mars GPU 路线（源码自建）

> 本文档覆盖 Mars HTHPCC **GPU 源码自建**路线（上游源码直接移植，非厂商二进制包），
> 含两条版本线：**1.16.1**（版本分支 `1.16.1-gpu`，tag `v1.16.1-gpu`）与 **1.10.0**
> （版本分支 `1.10.0`，tag `v1.10.0`）；工作线为 `main`。CPU 路线（零源码语义改动）
> 见 `1.16.1` 版本分支。

## 路线定位

faiss/gpu 是 32-lane warp 假设的 CUDA kernel 面。Mars 的 warp 为 **64 lane**，且
编译器内联汇编仅支持 32 位 `r` 约束、cu-bridge 无 PTX 指令级翻译。本路线不重写 kernel
算法，而是**激活并改写 faiss 上游既有的可移植路径**，使同一份源码在 Mars 上正确运行。

## 关键适配（四件套，均真机实证）

| # | 适配 | 文件 | 原理 |
|---|---|---|---|
| 1 | `kWarpSize = 64` | `faiss/gpu/utils/DeviceDefs.cuh` | 激活 faiss 自带 64-lane merge/sort network 分支 |
| 2 | warp shuffle 改走 cooperative_groups | `faiss/gpu/utils/WarpShuffles.cuh` | 原始 `__shfl_*_sync` 掩码为 32 位 `unsigned int`、无法命名 64 lane；改 `cg::tiled_partition<64>` 的 shfl 族（单点改写、全局生效） |
| 3 | global 访存走上游 ROCm C++ 路径 | `LoadStoreOperators.cuh` / `impl/PQCodeLoad.cuh` | 启用上游 `USE_AMD_ROCM` 分支的 `__builtin_nontemporal_load` + `ext_vector_type`（clang 基支持），绕开 62 处 `l`-约束 PTX |
| 4 | 位运算 / lane 原语 C++ 化 | `faiss/gpu/utils/PtxUtils.cuh` | `getBitfield`/`getLaneId`/lane 掩码以可移植 C++ 替代 PTX `bfe`/`%laneid`（内联汇编仅 `r` 约束） |

配套：`StandardGpuResources.cpp` 的 warpSize 断言放行 64。

> 平台级结论与可复用配方见 `mars-hpcc-sdk-patches`：缺口台账 GAPS #23（⬆️ 转支持）、
> #6（PTX→ROCm C++ 替代），配方 `recipes/htcc-warp64-cooperative-groups.md`（含原始
> shuffle 败 / cooperative_groups 胜的双探针实证）。RAPIDS/cuGraph 等 warp kernel 移植同理适用。

## 构建

```bash
bash build_mars_gpu.sh        # 产物 build-gpu/faiss/libfaiss.a + build-gpu/faiss/gpu/libfaiss_gpu.a
```

依赖 Mars HTHPCC 环境（SDK + cu-bridge + cmake 3.27.x + OpenBLAS + cu-bridge CUDA 兼容
kit）。脚本头部注释列出全部环境变量覆盖项。

## 验证状态

- ✅ **GpuIndexFlatL2 真机对拍 CPU：PASS**（`maxdist_err=5.7e-6`、0 不匹配，逐位一致到
  浮点精度；nbase=2000 / nq=20 / d=32 / k=5）
- ✅ **GpuIndexIVFFlat 真机对拍 CPU：PASS**（2026-12-26；FlatL2 + IVFFlat 双口径记入
  `v1.16.1-gpu` / `v1.10.0` Release 正文）
- ✅ **GpuIndexIVFPQ 真机对拍 CPU：PASS**（2026-12-26；随机数据严格有序标签门禁，
  `maxdist_err=7.2e-7` / 0 不匹配；1.16.1 / 1.10.0 双版本同结果。结构化数据平局口径
  见 KNOWN-ISSUES KI-GPU-IVFPQ-TIE）
- ✅ **GpuIndexIVFScalarQuantizer 真机对拍 CPU：PASS**（2026-12-26；QT_8bit，
  `maxdist_err=5.7e-6` / 0 不匹配；1.16.1 / 1.10.0 双版本同结果）
- ✅ **Python wheel、打包 / tag / Release：完成**（2026-12-26 双 Release：`v1.16.1-gpu` +
  `v1.10.0`；wheel 本地版本段 `+faiss<版本>.hpcc<SDK>`）

> 四族齐 = 与厂商 GPU 包（`hpcc-hcfaiss-1.10.0`）验证通过集（Flat/IVFFlat/IVFPQ/IVFSQ）
> 对齐；HNSW / 独立 SQ 两族两侧均无 GPU clone（上游 GPU 模块同构）。

## 已知边界

- 源码自建路线聚焦 kernel 正确性；性能调优（OpenBLAS target、warp 占用率）为后续项。
- `tiled_partition<64>` 要求 block 大小为 64 的倍数；子 warp（width < 64）语义需单独评估。
- GPU 对拍测试已入库 `mars/tests/gpu/`（C++ 对拍源 + 真机构建/排队脚本 + README）；
  并入 `run_all.sh` 一键 runner 为后续项（GPU 对拍需空闲卡窗口，默认 CPU runner 不承载）。
## 1.16.1 构建补遗（htcc 适配）

- **CUDA 翻译单元需 C++17**：1.16.1 的 `platform_macros.h` 使用 C++17
  `std::is_floating_point_v`，而 htcc 对 .cu 默认 C++14 → `build_mars_gpu.sh` 在
  `CMAKE_CUDA_FLAGS` 置 `-std=c++17`（host 侧 faiss 顶层已 `CMAKE_CXX_STANDARD 20`）。
- **optimal_kmeans 模块**（1.16.x 新增）：① `cp.async` PTX（sm_80、`l` 约束）经
  `FAISS_MARS_NO_CP_ASYNC` 构建宏走源码自带 `#else` 可移植拷贝分支；② `__vimin3_u32`
  （CUDA SIMD 内禀，htcc 无）→ 可移植标量 3-way min（与同组 `min2 = min(a,b)` 一致）。
- **验证**：GpuIndexFlatL2 真机对拍 CPU **PASS**（maxdist_err 3.8e-6 / 0 不匹配）。
  OptimalKMeans 索引数值对拍为后续项（Flat/IVF 不经过该模块）。
