# AGENTS.md — faiss-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、移植概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。上游 Faiss 自带的 agent 指南移存
> [docs/upstream-agents.md](docs/upstream-agents.md)（上游开发约定，仅供上游贡献参考）。

## 1. 仓库概述

- **项目**：[facebookresearch/faiss](https://github.com/facebookresearch/faiss)（高效相似度
  搜索与稠密向量聚类库，C++ 核心 + SWIG Python 绑定），内部版本线 **v1.16.1**
  （上游 tag，commit 44f29b1；版本单一事实源=`CMakeLists.txt` `project(VERSION)`）。
- **Mars 版本**：`faiss1.16.1.hpcc3.10.2.6`（wheel 本地版本段
  `1.16.1+faiss1.16.1.hpcc3.10.2.6`——点分形态与生态 torch wheel
  `+torch2.13.1.hpcc3.10.2.6` 先例一致；连字符形态在 PEP 427 wheel 文件名中有分隔歧义，故不取）。
- **目标栈**：Mars HTHPCC（hpcc）宿主机，**双路线**——CPU 路线（g++ 直编，无 CUDA 依赖面，
  版本分支 `1.16.1`）+ GPU 源码自建路线（warp-64 + cooperative_groups，工作线 `main`；
  版本分支 `1.16.1-gpu` / `1.10.0`，见 [mars/GPU.md](mars/GPU.md)）。
- **移植概要**：**零源码语义改动**——上游 C++ 核心与 SWIG 绑定原样构建
  （`FAISS_ENABLE_GPU=OFF` + `FAISS_OPT_LEVEL=dd` 运行时 SIMD dispatch + OpenBLAS 替代
  BLAS/LAPACK + 捆绑入 wheel）；唯一树内适配 = `faiss/CMakeLists.txt` dd 块
  `-mavx512fp16` 编译器能力探测剥离（GCC<12 无此 flag；SPR SQ kernel 实证仅用
  VNNI+BF16 内禀、零 FP16 内禀——构建系统层适配，语义不变，详见 §5.1）。
  构建编排 = 根目录 `build_mars.sh`；验证/覆盖率工具 = `tools/`。
  GPU 路线 = 激活并改写上游自带可移植路径（非 kernel 算法重写）：`kWarpSize=64` +
  cooperative_groups shuffle + 上游 ROCm C++ global 访存 + PtxUtils 位原语 C++ 化 +
  optimal_kmeans 可移植拷贝路径；构建编排 = 根目录 `build_mars_gpu.sh`，详见
  [mars/GPU.md](mars/GPU.md)（warp-64 shuffle / PTX 替代配方维护于平台补丁仓
  `mars-hpcc-sdk-patches`，GAPS #6/#23）。
- **wheel 形态**：`faiss-1.16.1+faiss1.16.1.hpcc3.10.2.6-cp312-cp312-manylinux_2_35_x86_64.whl`
  （dist 名=faiss，import=faiss 不变，API 使用方式不变；cp312 版本特定，未启用 abi3）。
- **分支**：`main`（GPU 源码自建工作线，含 CPU 全面）+ `1.16.1`（CPU 版本分支，与上游
  tag 字面对齐）+ `1.16.1-gpu` / `1.10.0`（GPU 发布标记分支，对应 tag `v1.16.1-gpu` /
  `v1.10.0`）。
- **覆盖率**：见 [COVERAGE.md](COVERAGE.md)（API 100% vs 官方 faiss-cpu；索引 108/108；
  cuvs 用例级替代矩阵衔接）。

## 2. 迁移规则与工具

- 本包**无符号迁移/命名转换**（零禁串风险面=上游源码原样；推送前仍跑子串级审计）。
- 通用方法论：`mars-hpcc-offline-build` 技能（离线真机 venv 编译运行）；
  发布规范：`mars-hpcc-github` 技能。
- 上游开发约定（风格/测试/索引设计）：[docs/upstream-agents.md](docs/upstream-agents.md)。

## 3. 目录结构

- `faiss/` — 上游 C++ 核心（索引实现 + SIMD dd 派发 + `python/` SWIG 绑定）。
- `faiss/python/` — SWIG 接口（`swigfaiss.swig`）、loader（CPU 指令集选模块）、
  class/extra/array wrappers、`setup.py`（旧式打包路径=wheel 布局权威参照）。
- `c_api/` — C API（本包 `FAISS_ENABLE_C_API=OFF` 不构建）。
- `tests/` — 上游 C++/Python 测试（`BUILD_TESTING=OFF` 不构建；Python 测试可独立跑）。
- `demos/ benchs/ tutorial/ perf_tests/` — 上游示例/基准（`FAISS_ENABLE_EXTRAS=OFF` 不构建）。
- `contrib/` — Python 扩展包（faiss.contrib*：torch 集成/e_means/optimal_kmeans 等，入 wheel）。
- `tools/` — **本移植新增**：`build_mars.sh` 配套验证/覆盖率工具
  （`verify_recall.py` Track A、`oracle_protocol.py` Track B、`api_coverage.py` 覆盖率、
  `diag_probe.py` 诊断探针）。
- `docs/upstream-agents.md` — 上游 agent 指南（移存）。
- `COVERAGE.md` — 覆盖率报告（索引/API/cuvs 替代矩阵）。
- `build_mars.sh` — 一键构建编排（venv→OpenBLAS→cmake→install→捆绑→wheel）。
- `mars/` — **本移植新增**（§6A 规范目录）：`README/QUICK_START/ENV/PERF/PROMPT` +
  `docs/`（PORT-HISTORY/KNOWN-ISSUES/PORT-DIFF/UPSTREAM-TRACK）+ `reports/`（四态清单）+
  `tests/`（`run_all.sh` 一键 runner + `test_dd_dispatch.py`）+ `benchmarks/`（脚本+原始数据）+
  `samples/`（ann_search demo）+ `scripts/`（install_deps.sh）+ `requirements.txt` +
  `README.orig.md`（上游 README 备份）。

## 4. 构建指南

### 4.1 前置（真机）

- Ubuntu 22.04 x86_64，g++ 11.4（C++20 + `<bit>` 支持——`build_mars.sh` 内置探针门禁）。
- `/opt/conda/bin/python3.12`（基础解释器；生态 Python=3.12）。
- 离线 wheels 目录（`DEPS_DIR`）：cmake(<4)/ninja/swig(≥4.2)/numpy(cp312)/packaging/
  setuptools/wheel/pip——本地 PyPI 下载后 tar 带入（air-gapped）。
- OpenBLAS 源码树（`OPENBLAS_SRC`，v0.3.34 实证）——真机无系统 BLAS/LAPACK，faiss
  `find_package(BLAS REQUIRED)` 硬依赖。
- 本仓源码树（含 `build_mars.sh`）。

### 4.2 环境变量（完整口径）

```bash
export PY_BASE=/opt/conda/bin/python3.12        # 基础解释器
export VENV=$HOME/venv-faiss                    # 构建 venv（脚本自建）
export DEPS_DIR=$HOME/faiss-mars-work-src/deps  # 离线 wheels
export OPENBLAS_SRC=$HOME/faiss-mars-work-src/openblas-src
export OPENBLAS_TARGET=HASWELL                  # 广基线（AVX2/FMA）
export BUILD_DIR=$HOME/faiss-mars-build         # 构建/staging/wheel 输出
export JOBS=5                                   # 限核口径（§4.5）
export HPCC=/opt/hpcc                           # SDK 版本探测源（Version.txt）
```

### 4.3 构建步骤

```bash
cd faiss-mars
taskset -c 0-7 nice -n 10 bash build_mars.sh            # 全量（首建）
# 续 build（增量）：
SKIP_OPENBLAS=1 CLEAN_BUILD=0 taskset -c 0-7 nice -n 10 bash build_mars.sh
```

流程（`build_mars.sh` 六步，日志落 `$BUILD_DIR/logs/`）：
0. 探针：g++ C++20 `<bit>`（countr_zero/popcount/bit_width constexpr）编译门禁。
1. venv：`python3.12 -m venv` + 离线 pip（cmake/ninja/swig/numpy/packaging/setuptools/wheel）。
2. OpenBLAS：`make -j$JOBS TARGET=$OPENBLAS_TARGET USE_OPENMP=1`（产物在源码根
   `libopenblas_<target>p-r<ver>.so`，SONAME=`libopenblas.so.0`）。
3. cmake（Ninja）：`-DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=ON -DFAISS_OPT_LEVEL=dd
   -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DFAISS_ENABLE_MKL=OFF
   -DFAISS_ENABLE_EXTRAS=OFF -DFAISS_ENABLE_C_API=OFF -DBLAS_LIBRARIES=<openblas>
   -DLAPACK_LIBRARIES=<openblas> -DPython3_EXECUTABLE=<venv> -DSWIG_EXECUTABLE=<venv>
   -DCMAKE_MAKE_PROGRAM=<venv ninja> -DCMAKE_INSTALL_RPATH=$ORIGIN`。
4. `cmake --install` → `$BUILD_DIR/staging/faiss/`（包树：libfaiss.so + _swigfaiss.so +
   swigfaiss.py + py 文件 + contrib/）。
5. 捆绑：OpenBLAS 实体库按 SONAME 拷入 `staging/faiss/`（libfaiss.so RUNPATH=$ORIGIN
   就地解析——免 auditwheel 自足 wheel）。
6. wheel：生成 pyproject（dist=faiss，version=`1.16.1+faiss1.16.1.hpcc3.10.2.6`，
   package-data 含 `*.so.*`/contrib 数据文件）→ `pip wheel --no-build-isolation` →
   tag 重 stamp `cp312-cp312-manylinux_2_35_x86_64`（setuptools 无 build_ext 步骤会误判
   py3-none-any）→ sha256 落盘。

### 4.4 产物与安装实测

- wheel：`$BUILD_DIR/dist/faiss-1.16.1+faiss1.16.1.hpcc3.10.2.6-cp312-cp312-manylinux_2_35_x86_64.whl`
  （~14 MB；sha256 见 `$BUILD_DIR/dist/SHA256SUMS`）。
- 安装：`pip install <wheel>`（独立 venv；numpy>=1.25 + packaging 为运行依赖）。
  实测：本地版本段解析 OK、`import faiss` OK（RUNPATH 链生效）、冒烟搜索 OK。
- **禁装 fa-venv**（生态主 venv，严禁 pip install 污染）；测试用 `~/venv-faiss-test`，
  官方参照用 `~/venv-faiss-ref`。

### 4.5 内存/资源提示（实机口径）

- 共享真机：编译/CPU 测试一律 `taskset -c 0-7 nice -n 10` + `JOBS=4~6`（禁 -j16）。
- SWIG 生成物 `swigfaiss_wrap.cxx` ~12.4 MB 单编译单元——编译峰值内存数 GB（真机 2 TB 无虞）。
- dd 模式全量构建（-j5 限核）约 10-15 min；OpenBLAS 全量约 5-10 min；增量续 build 秒级。
- 构建 detached：`nohup setsid ... < /dev/null &` + 独立轮询（单条 ssh <280s）。

## 5. 已知问题与规避（实机编译/验证总结）

1. **GCC 11.4 无 `-mavx512fp16`**（faiss dd 块 SPR per-file flags 含之）→ 规避：
   `faiss/CMakeLists.txt` dd 块改 `check_cxx_compiler_flag` 守护剥离（本包唯一树内适配；
   `sq-avx512-spr.cpp` 实证仅用 VNNI+BF16 内禀——`_mm512_dpbusd_epi32`/`_mm512_dpbf16_ps`，
   GCC 11.4 头文件均声明、`-mavx512vnni/-mavx512bf16` 实证可编译）。
2. **OpenBLAS 产物位置/命名**：实体库在源码根（非 `lib/`），`libopenblas.so(.0)` 为软链；
   SONAME=`libopenblas.so.0` → 捆绑文件必须按 SONAME 命名（DT_NEEDED 匹配）。
3. **setuptools wheel tag 误判**：预构建 .so 直接入包（无 build_ext）→ tag=py3-none-any →
   `build_mars.sh` 重 stamp cp312-cp312-manylinux_2_35_x86_64。
4. **package-data 缺 `*.so.*`**：`libopenblas.so.0` 不被 `*.so` 匹配 → 显式列入；
   contrib 数据文件（torch/README.md、e_means/figure/* 等）需显式 package-data（68/68 对齐官方）。
5. **SDK Version.txt 带 `Version:` 前缀** → 版本探测需 `sed 's/[^0-9.]//g'`。
6. **验证脚本 API 坑（faiss 1.16.1 实证）**：
   - `METRIC_INNER_PRODUCT` 返回**原始点积、降序**（非负点积）——暴力基准须同口径；
   - 二值索引 hamming 为整数 → top-k labels 序受平局影响，精确性门禁用**排序距离多重集全等**；
   - `nprobe`/`efSearch` 为搜索时参数、**不序列化**——read_index 后须显式重设；
   - `IndexHNSW` 为抽象基类（add 报 "use IndexHNSWFlat instead"）→ 用 `IndexHNSWFlat`；
   - `IndexScalarQuantizer(d, qtype, metric)` 参数序（qtype 在前）；
   - `Kmeans` 无 `assignments` 属性 → 用 `km.assign(x)`；
   - 二值向量须 `np.packbits`（d bits → d/8 bytes，否则 `assert d == code_size`）。
7. **各向同性高斯数据 = IVF 最坏情况**（nprobe=16/100 召回 ~0.005——官方 wheel 对照实验
   三方一致）→ 召回门禁设在聚类（mixture-of-gaussians、查询点同簇）数据上；IVF 机制门禁用
   全扫描==精确（nprobe=nlist）。
8. **IVFPQ 紧聚类召回可为 0**（簇内 top-k 间隙 < PQ 近似误差；官方 wheel 同值对照）→
   MEASURED 无门禁项；语义等价由 oracle（索引文件跨构建加载对拍）覆盖。
9. SWIG 4.5.1（pip wheel）× faiss 1.16.1 接口实证兼容（生成 12.4 MB wrapper 零错误；
   生成 py 为包相对导入 `from . import _swigfaiss`）。
10. faiss-gpu 参照 wheel（138.8 MB）本地下载网络超时未获取 → 上游全集 GPU 面改静态提取
    （`api_coverage.py extract-gpu-static`）；如获取 wheel 可一步交叉复核（COVERAGE.md §2.2）。

## 6. 验证状态（真机已完成，2026-12-23；2026-12-25 全量复核）

- ✅ 构建：g++ 11.4 + cmake 3.31.10 + Ninja + SWIG 4.5.1 + OpenBLAS 0.3.34（HASWELL/OpenMP）
  + numpy 2.5.5；dd 运行时 SIMD dispatch；wheel 14 MB 自足（捆绑 OpenBLAS，$ORIGIN）。
- ✅ **Track A（绝对验证）12/12 PASS，stderr 0 字节（零 HCR 门禁）**：FlatL2/FlatIP 精确
  （rel err ~3e-7）、BinaryFlat 排序距离逐位一致、IVFFlat 全扫描==精确、HNSW efSearch 单调、
  序列化 round-trip、kmeans sanity、聚类召回 IVFFlat=1.0000 / HNSW=0.9910 / SQ(fp16)=0.9440 /
  factory=1.0000（IVFPQ=MEASURED，官方对照同值）。数据：`tools/verify_recall.py` →
  `verify_recall.json`。
- ✅ **Track B（官方 oracle）4/4 PASS**：vs 官方 faiss-cpu 1.16.1 wheel（独立 venv），
  flat/ivfflat/hnsw/ivfpq labels 100% 全等；ivfflat/hnsw/ivfpq 距离**逐位一致**；
  flat rel err 3.7e-7（OpenBLAS 版本差）→ **语义等价实证**。协议：`tools/oracle_protocol.py`。
- ✅ **API 覆盖率 100.0%**（751/751 vs 官方 faiss-cpu，成员级 0 不匹配）；vs 上游全集
  94.11%（751/798，缺 47=GPU 面）；索引 108/108（=官方 wheel 面 100%）。
  产物：`tools/api_coverage.py` → COVERAGE.md §5.3 清单。
- ✅ pip install 实测：本地版本段 `1.16.1+faiss1.16.1.hpcc3.10.2.6` 解析/安装/导入 OK。
- 逐项数据与复现命令：[COVERAGE.md](COVERAGE.md) §5。

### 6.1 2026-12-25 全量复核（功能测试闭环，零源码改动）

真机（venv-faiss-test 装 HEAD 对应 wheel + venv-faiss-ref 官方参照）一键 runner
`mars/tests/run_all.sh` 实跑：**PASS=10 FAIL=0 SKIP=0**（相对路径自检通过）：

- ✅ env probe / import / 版本段 OK；
- ✅ **dd 运行时 SIMD dispatch 7/7 PASS**（`mars/tests/test_dd_dispatch.py`）：
  `has_dynamic_dispatch()=True`；本机（Xeon Platinum 8462Y+，SPR）分派至
  **AVX512_SPR** 级且与 /proc/cpuinfo 能力一致；`get_dispatched_level()==get_level()`；
  AVX2/AVX512/VPOPCNT/SPR 四级均编译在库；**AVX2 降级回退后搜索仍逐位精确**
  （-mavx512fp16 剥离后运行时分派正确性实证）；非法层级（ARM_NEON）正确抛错；
  dd 构建加载单一通用 SWIG 模块（`faiss.swigfaiss`）；
- ✅ Track A 12/12 PASS（复核 2026-12-23 结论）；
- ✅ Track B oracle 4/4 PASS：flat/ivfflat/hnsw/ivfpq labels 100% 全等
  （match_fraction=1.0）、ivfflat/hnsw/ivfpq 距离 rel err=0.0（逐位一致）；
- ✅ API surface：751/751=100.0%、成员级 0 不匹配（vs 入库官方参照 surface）；
- ✅ 索引面：108/108（全集口径 108/141=76.6%，GPU/cuVS 定界）。

### 6.2 测试覆盖明细（§5A 四态）

- 涉及类别：**算子（索引/算法面）** + **函数 API**（无 CLI/服务/Web 面）。
- 四态清单：[mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)（索引 108✅/
  GPU+cuVS 33❌/初判 0/转支持 0）、[mars/reports/api-coverage.md](mars/reports/api-coverage.md)
  （API 751✅/GPU 面 47❌/初判 0/转支持 0）——原因均具体、与
  [mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md) 互引。
  **注**：四态清单以 CPU wheel 为口径；GPU wheel 四族（Flat/IVFFlat/IVFPQ/IVFSQ）
  真卡对拍 PASS 的「转支持」重定界为后续项（见 COVERAGE.md §3.1 注记）。
- GPU 路线对拍测试：[mars/tests/gpu/](mars/tests/gpu/)（2026-12-26 入库；真机 C++ 对拍 +
  排队 runner，见其 README）。
- 复现入口：`bash mars/tests/run_all.sh`（一键六步；oracle 步条件依赖参照 venv，
  缺失时 SKIP 并注明）；测试条件与数据：[COVERAGE.md](COVERAGE.md) §5、
  [mars/PERF.md](mars/PERF.md)（基准绝对值）。

### 6.3 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 全树红线（推送前） | main 树（docs/tests/mars/ 新增后） | **AUDIT PASS**（禁串/CI/运维/README 型号/X 系型号/README SDK 版本号六项零命中） | 零命中 | 推送（GitHub+Gitee） |
| 2026-12-25 | commit 文本审计 | 3 条增量 commit message（--text） | 零版本号/零禁串/零型号命中 | 零命中 | 按 Conventional 提交 |
| 2026-12-25 | 远端描述回读（--desc） | mzyuan-metax/faiss-mars | **DESC PASS**（`faiss on Mars HTHPCC Platform`，§4.2 模板） | 零命中 | 无需变更 |
| 2026-12-26 | 全树红线（推送前） | main 树（GPU 路线台账同步：GPU.md/AGENTS/COVERAGE） | **AUDIT PASS**（禁串/CI/运维/README 型号/X 系型号/README SDK 版本号六项零命中） | 零命中 | 推送（GitHub+Gitee） |
| 2026-12-26 | commit 文本审计 | 增量 commit message（--text） | 零版本号/零禁串/零型号命中 | 零命中 | 按 Conventional 提交 |
| 2026-12-26 | 全树红线（推送前） | main 树（IVFPQ/IVFSQ 对拍台账 + mars/tests/gpu/ 入库后） | **AUDIT PASS**（六项零命中） | 零命中 | 推送（GitHub+Gitee） |
| 2026-12-26 | commit 文本审计 | IVFPQ/IVFSQ 对拍 commit message（--text） | 零版本号/零禁串/零型号命中 | 零命中 | 按 Conventional 提交 |

## 7. 已知限制/边界

1. **GPU 索引族（GpuIndex* 47 名）**：源码自建路线已可用——工作线 `main`、版本分支
   `1.16.1-gpu` / `1.10.0`（tag 已发布；**Flat/IVFFlat/IVFPQ/IVFSQ 四族真卡对拍 CPU
   全 PASS**，2026-12-26，详见 [mars/GPU.md](mars/GPU.md)；PQ 平局口径见
   KNOWN-ISSUES KI-08）。路线 = 激活并改写上游自带可移植路径（warp-64 + cooperative_groups
   + ROCm C++ 访存 + PtxUtils C++ 化）；原「直接翻译=死路」定界仍成立（32-lane warp 假设
   + 79 .cu/76 处 asm/PTX 引用 vs 64-lane + 无 PTX 指令级翻译）。剩余边界：HNSW / 独立 SQ
   无 GPU clone（上游 GPU 模块同构）；性能调优为后续项。GPU 加速场景替代仍含 hcFaiss
   厂商包路线（**已获取并真机验证**：`hpcc-hcfaiss-1.10.0` GPU 包，GpuIndexFlat/IVFFlat/
   IVFPQ/IVFSQ GPU 搜索与 CPU 逐位一致，HNSW/独立 SQ 无 GPU clone——能力面 + 选型口径见
   COVERAGE.md §3.1.1；厂商包 1.10.0 vs 本包 1.16.1 版本代差为现况约束）。
2. **cuVS Cagra 族（GPU 侧）未构建**；CPU 侧 `IndexHNSWCagra`（faiss 1.16.1 自带）已支持。
   cuvs 特有索引（VAMANA/SCANN/tiered/ball_cover/composite）无 faiss 对应。
3. **cp312-only** wheel（未启用 abi3；CMake 留 SKBUILD_SABI_VERSION 路径可重建）。
4. BLAS=OpenBLAS 0.3.34 HASWELL 基线（非 MKL；广谱 x86_64 可运行，非本机最优调优）。
5. `IndexIVFRaBitQSSD`（磁盘 IVF）未绑定=上游 CPU wheel 同态（FAISS_ENABLE_DISK_IVF=OFF）。
6. C API / demo / benchs / tutorial 不构建（上游 wheel 同态开关）。
7. contrib.torch 需 torch（可选依赖，与上游同态）。
8. IndexIVFPQ 召回对数据分布敏感（使用方调优职责）。

## 8. 相关技能

- `mars-hpcc-offline-build` —— 离线真机 venv 编译运行方法论（本包构建口径来源）。
- `mars-hpcc-github` —— 发布规范（README/AGENTS/审计/孤儿提交/Release）。
- `mars-hpcc-dev-libraries` —— SDK 库索引（hcFaiss 手册语境：GPU 加速面替代路线参照）。
- `mars-hpcc-sdk-patches` —— 平台补丁仓：GPU 路线的 warp-64 shuffle 配方
  （`recipes/htcc-warp64-cooperative-groups.md`）与 PTX→ROCm C++ 替代配方
  （`recipes/ptx-rocm-cxx-substitution.md`）在此维护（GAPS #6/#23）——此部分在平台补丁
  `mars-hpcc-sdk-patches` 中维护，非本仓自身适配成果。