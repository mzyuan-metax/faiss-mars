# ENV.md — 真机环境快照（faiss-mars）

> 离线真机环境事实记录（无 IP/凭据/内网路径之外的运维信息；本文件不含凭据）。
> 约束与踩坑见根 [AGENTS.md](../AGENTS.md)；构建步骤见 [QUICK_START.md](QUICK_START.md)。
> 快照日期：2026-12-25。

## 硬件 / 系统

| 项 | 值 |
|---|---|
| CPU | Intel Xeon Platinum 8462Y+（Sapphire Rapids，128 核） |
| 内存 | 2015 GB |
| GPU | Mars GPU ×2（本项目 **CPU 路线不占用**；GPU 纪律仍守） |
| OS | Ubuntu 22.04.5 LTS |
| 内核 | 5.15.0-119-generic |

## 软件栈

| 项 | 值 |
|---|---|
| HTHPCC SDK | 3.10.2.6（`/opt/hpcc`；本项目仅用于版本探测——CPU 路线无编译耦合） |
| 编译器 | g++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0（C++20 + `<bit>` 探针门禁） |
| cmake | 3.31.10（构建 venv 内） |
| ninja / swig | venv 内（swig ≥ 4.2；SWIG 4.5.1 × faiss 1.16.1 实证兼容） |
| 基础解释器 | /opt/conda/bin/python3.12（Python 3.12.11） |

## Python 环境（venv 布局）

| venv | 用途 | 关键包 |
|---|---|---|
| `~/venv-faiss` | 构建 venv（`build_mars.sh` 自建） | cmake/ninja/swig/numpy/packaging/setuptools/wheel |
| `~/venv-faiss-test` | 测试 venv（装 faiss-mars wheel） | faiss `1.16.1+faiss1.16.1.hpcc3.10.2.6`、numpy 2.5.5、packaging 26.4 |
| `~/venv-faiss-ref` | 官方参照 venv（oracle 对拍） | faiss-cpu 1.16.1（官方 wheel） |

**禁装生态主 venv**（fa-venv）——faiss 只装上述专用 venv。

## 构建物料（air-gapped 离线来源）

| 物料 | 位置口径 | 说明 |
|---|---|---|
| 离线 wheels（`DEPS_DIR`） | `~/faiss-mars-work-src/deps` | 本地 PyPI 下载后 tar 带入 |
| OpenBLAS 源码（`OPENBLAS_SRC`） | `~/faiss-mars-work-src/openblas-src` | v0.3.34；TARGET=HASWELL，SONAME=libopenblas.so.0 |
| 源码树 | `~/faiss-mars-work-src/faiss-mars` | 与仓库 HEAD 同步（tar over ssh） |
| 构建输出（`BUILD_DIR`） | `~/faiss-mars-build` | logs/ staging/ dist/（wheel + SHA256SUMS） |

## 环境变量集合（构建口径）

```bash
export PY_BASE=/opt/conda/bin/python3.12
export VENV=$HOME/venv-faiss
export DEPS_DIR=$HOME/faiss-mars-work-src/deps
export OPENBLAS_SRC=$HOME/faiss-mars-work-src/openblas-src
export OPENBLAS_TARGET=HASWELL
export BUILD_DIR=$HOME/faiss-mars-build
export JOBS=5
export HPCC=/opt/hpcc
```

运行时（测试/基准）无必需环境变量；faiss wheel 自足（捆绑 OpenBLAS，RUNPATH
`$ORIGIN` 就地解析）。SDK `Version.txt` 带 `Version:` 前缀——版本探测需
`sed 's/[^0-9.]//g'` 剥离。

## 资源纪律（共享机）

- 编译/CPU 测试：`taskset -c 0-7 nice -n 10` + `JOBS=4~6`（禁 -j16）。
- 长任务 detached：`nohup setsid ... < /dev/null &` + 独立轮询。
- 本项目不占 GPU；如未来涉及 GPU 面，按工作区 GPU 排队/释放闭环纪律执行。