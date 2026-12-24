# QUICK_START — faiss-mars 详细编译/验证/运行

根目录 README 的「编译/验证/运行」三节只留可复制代码块；完整步骤、环境口径与
注意事项收录于此。环境快照见 [ENV.md](ENV.md)，约束与踩坑见根
[AGENTS.md](../AGENTS.md) §4/§5。

## 1. 编译（真机，air-gapped）

### 1.1 前置

- Ubuntu 22.04 x86_64，g++ ≥ 11（C++20 + `<bit>`；`build_mars.sh` 内置探针门禁）。
- 基础解释器 `/opt/conda/bin/python3.12`。
- 离线依赖 wheels 目录（`DEPS_DIR`）：cmake(<4)/ninja/swig(≥4.2)/numpy(cp312)/
  packaging/setuptools/wheel/pip。
- OpenBLAS 源码树（`OPENBLAS_SRC`，v0.3.34 实证）——真机无系统 BLAS/LAPACK。

### 1.2 环境变量

```bash
export PY_BASE=/opt/conda/bin/python3.12
export VENV=$HOME/venv-faiss                     # 构建 venv（脚本自建）
export DEPS_DIR=$HOME/faiss-mars-work-src/deps
export OPENBLAS_SRC=$HOME/faiss-mars-work-src/openblas-src
export OPENBLAS_TARGET=HASWELL                   # 广基线（AVX2/FMA）
export BUILD_DIR=$HOME/faiss-mars-build
export JOBS=5                                    # 限核口径
export HPCC=/opt/hpcc                            # SDK 版本探测源
```

### 1.3 构建

```bash
cd faiss-mars
taskset -c 0-7 nice -n 10 bash build_mars.sh                    # 全量首建（~15-25 min）
SKIP_OPENBLAS=1 CLEAN_BUILD=0 taskset -c 0-7 nice -n 10 bash build_mars.sh   # 增量
```

六步流程：探针 → venv 离线装 → OpenBLAS → cmake（`FAISS_ENABLE_GPU=OFF` +
`FAISS_OPT_LEVEL=dd` + BLAS/LAPACK 指向 OpenBLAS）→ install staging → 捆绑
OpenBLAS（按 SONAME `libopenblas.so.0` 入包树，RUNPATH=$ORIGIN）→ wheel
（重 stamp cp312 tag）。日志落 `$BUILD_DIR/logs/`。

注意事项：
- SWIG 生成物 `swigfaiss_wrap.cxx` ~12.4 MB 单编译单元，峰值内存数 GB；
  `-j` 过高会 OOM 风险（2 TB 内存机器无虞，共享机仍守 JOBS=4~6）。
- 长构建用 detached：`nohup setsid ... < /dev/null &` + 独立轮询。
- **禁装生态主 venv**；测试用 `~/venv-faiss-test`，官方参照用 `~/venv-faiss-ref`。

## 2. 验证（真机）

### 2.1 一键功能测试（推荐）

```bash
# 测试 venv 装有 faiss-mars wheel；官方 oracle 对拍需参照 venv（可选）
taskset -c 0-7 nice -n 10 bash mars/tests/run_all.sh
# 覆盖：env probe / dd dispatch / Track A 绝对验证 / Track B 官方 oracle /
#       API surface diff / 索引面 recompute；日志落 mars/tests/results/
```

### 2.2 单项工具

```bash
VENV=/home/test/venv-faiss-test   # 装有 faiss-mars wheel 的 venv
REF=/home/test/venv-faiss-ref     # 装有官方 faiss-cpu 的参照 venv（oracle 用）

$VENV/bin/python tools/verify_recall.py --json verify_recall.json   # Track A（12 门禁）
$VENV/bin/python mars/tests/test_dd_dispatch.py --json dd.json     # dd SIMD 分派
$VENV/bin/python tools/api_coverage.py dump --out surface.json     # surface 采集
$VENV/bin/python tools/api_coverage.py diff --mars surface.json \
    --ref coverage/surface_official.json --csv api.csv --json api.json
```

Track B oracle 协议（四角色，两侧 venv 分别执行）：

```bash
$VENV/bin/python tools/oracle_protocol.py gen    --workdir /tmp/faiss-oracle
$VENV/bin/python tools/oracle_protocol.py build  --workdir /tmp/faiss-oracle   # mars 侧
$REF/bin/python   tools/oracle_protocol.py search --workdir /tmp/faiss-oracle  # 官方侧
$VENV/bin/python tools/oracle_protocol.py compare --workdir /tmp/faiss-oracle
```

判定口径：labels 100% 全等 + 距离 rel err < 1e-4（实际 ivfflat/hnsw/ivfpq
逐位一致，flat rel ~3.7e-7 = OpenBLAS 版本差）。

## 3. 运行（安装 + 使用）

```bash
$VENV/bin/pip install faiss-1.16.1+faiss1.16.1.hpcc3.10.2.6-cp312-cp312-manylinux_2_35_x86_64.whl
```

wheel 自足（捆绑 OpenBLAS，`$ORIGIN` 定位）；运行依赖 numpy≥1.25 + packaging
（见 `mars/requirements.txt`，离线安装用 `mars/scripts/install_deps.sh`）。

Demo 案例：`mars/samples/ann_search/`（精确 vs IVF vs HNSW 召回/延迟对比，
一案例一文件夹，自带 README 与真机运行结果）。

### 使用注意（faiss 1.16.1 API 坑，AGENTS.md §5.6 摘要）

- `METRIC_INNER_PRODUCT` 返回**原始点积、降序**；
- `nprobe`/`efSearch` 为搜索时参数、**不序列化**（read_index 后须重设）；
- `IndexHNSW` 为抽象基类 → 用 `IndexHNSWFlat`；
- 二值向量须 `np.packbits`；`IndexScalarQuantizer(d, qtype, metric)` qtype 在前。