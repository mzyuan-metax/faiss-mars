# PORT-DIFF — 相对上游 faiss v1.16.1 的差异清单

> 移植原则：**零源码语义改动**。上游 C++ 核心与 SWIG 绑定原样构建；
> 差异全部在构建系统层/打包层。本清单便于复盘与向上游回馈。

## 1. 唯一树内适配：`faiss/CMakeLists.txt` dd 块 `-mavx512fp16` 能力探测剥离

- **位置**：`faiss/CMakeLists.txt`，`FAISS_OPT_LEVEL=dd` 分支的 SPR per-file
  flags 块（`FAISS_SIMD_AVX512_SPR_SRC` 的 `set_source_files_properties`）。
- **现象**：上游 dd 块对 SPR 源文件硬编码 `-mavx512fp16`；GCC < 12 不识别该
  flag → 构建失败（真机 g++ 11.4）。
- **适配**：改为 `check_cxx_compiler_flag("-mavx512fp16" ...)` 守护——支持则
  追加，不支持则以已支持子集（`-mavx512vnni -mavx512bf16` 等）编译。
- **语义论证**：SPR SQ kernel（`sq-avx512-spr.cpp`）实证仅用 AVX512-VNNI +
  AVX512-BF16 内禀（`_mm512_dpbusd_epi32` / `_mm512_dpbf16_ps`），**零 FP16
  内禀**；GCC 11.4 头文件均声明上述内禀、`-mavx512vnni/-mavx512bf16` 实证可
  编译。剥离的 flag 对该 TU 的指令生成无影响 → 语义不变。
- **验证**：dd 全量构建通过 + Track A/B 全 PASS + `mars/tests/test_dd_dispatch.py`
  实证运行时按 CPU 能力正确分派（本机 SPR → AVX512_SPR 级；AVX2 降级回退
  结果仍精确）。

## 2. 构建编排（仓根新增，不改上游文件）

| 文件 | 内容 |
|---|---|
| `build_mars.sh` | 六步编排：探针 → venv 离线装 → OpenBLAS（TARGET=HASWELL）→ cmake（`FAISS_ENABLE_GPU=OFF` `FAISS_OPT_LEVEL=dd` BLAS/LAPACK→OpenBLAS `RUNPATH=$ORIGIN`）→ install staging → 捆绑 OpenBLAS（按 SONAME）→ wheel（重 stamp cp312 tag） |
| `tools/` | 验证/覆盖率工具（`verify_recall.py` Track A、`oracle_protocol.py` Track B、`api_coverage.py`、`diag_probe.py`） |
| `coverage/` | 覆盖率机器可读产物（surface JSON/CSV、verify_recall/oracle 结果） |
| `mars/tests/` | 功能测试闭环（`run_all.sh` 一键 + `test_dd_dispatch.py`） |
| `mars/` 其余 | 文档/基准/示例/脚本（§6A 规范目录） |

## 3. 构建开关差异（与上游默认/官方 wheel 对齐，非裁剪）

- `FAISS_ENABLE_GPU=OFF`（CPU 路线定界；GPU 面架构性不兼容，见
  `mars/reports/ops-coverage.md`）；
- `FAISS_ENABLE_MKL=OFF` + BLAS/LAPACK→OpenBLAS 0.3.34（构建环境无 MKL；
  oracle 对拍实证语义等价）；
- `BUILD_TESTING=OFF` / `FAISS_ENABLE_EXTRAS=OFF` / `FAISS_ENABLE_C_API=OFF`
  （官方 faiss-cpu wheel 同态——C API/demos/benchs 不随 wheel 分发）；
- 上游文件**零删除**：`c_api/`、`demos/`、`benchs/`、`tutorial/` 等全部保留在树内。

## 4. 向上游回馈候选

- dd 块 `-mavx512fp16` 的 `check_cxx_compiler_flag` 守护化（本适配）可作上游
  PR 候选——对 GCC 11 用户同样受益（上游 issue 语境：GCC<12 构建失败）。