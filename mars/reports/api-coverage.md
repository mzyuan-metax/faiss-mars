# api-coverage — 函数 API 覆盖率清单（四态）

> 覆盖类别：函数 API（faiss 公开 API 面）。口径：`dir(faiss)` 非下划线名字
> （类/函数/模块/常量，含 `faiss.contrib*` 子包）+ 成员级对拍。
> 测量日期：2026-12-23（复核 2026-12-25）｜产物：`coverage/api_coverage.csv` /
> `api_coverage_vs_full.csv` / surface JSON ×4。
> 复现：`bash mars/tests/run_all.sh`（步骤 api_dump / api_diff / indexes）。

## 总览

| 参照面 | 参照总数 | 支持 ✅ | 覆盖率 |
|---|---|---|---|
| 官方 faiss-cpu 1.16.1（运行时 introspection） | 751 | **751** | **100.0%**（成员级 0 类不匹配） |
| 上游全集（CPU 751 + GPU 静态提取 47） | 798 | 751 | 94.11% |

## 支持清单（✅）

- **751/751 名字全等**（vs 官方 faiss-cpu 1.16.1）：逐名状态见
  `coverage/api_coverage.csv`（status: match）；**成员级对拍 0 个类不匹配**
  （绑定层零改动——swigfaiss.swig 原样，SWIG 4.5.1 重生成）。
- 覆盖内容：全部 108 索引类（含构造/训练/搜索/序列化/参数方法）、
  `index_factory` / `Kmeans` / `Clustering` / `PCAMatrix` / 度量常量 /
  `contrib*` 子包（torch 集成需可选 torch 依赖、e_means/optimal_kmeans 纯
  Python——与官方同态）。
- 验证方式：`tools/api_coverage.py dump`（真机测试 venv 运行时 introspection）
  + `diff`（vs 入库官方参照 surface）——runner 步骤 api_dump/api_diff 复核
  2026-12-25 通过（100.0%，0 不匹配）。

## 不支持清单（❌，原因具体）

| 项 | 数量 | 不支持原因 | 替代路径 |
|---|---|---|---|
| GPU 专属 API 面（GpuIndex* 类 + GpuResources/GpuAutoTune/GpuCloner/GpuDistance/GpuIcmEncoder/GpuIndexConfig 等） | 47 | CUDA 32-lane warp kernel 面架构性不兼容（同 ops-coverage）；`FAISS_ENABLE_GPU=OFF` 不构建 | CPU API 面（本包主体）；hcFaiss 厂商包路线 |
| `IndexIVFRaBitQSSD` 绑定 | 1 | `FAISS_ENABLE_DISK_IVF=OFF`（上游默认）——官方 faiss-cpu wheel 亦未绑定 | IndexIVFRaBitQ / IndexRaBitQ（内存版，已支持） |
| C API（`c_api/`） | — | `FAISS_ENABLE_C_API=OFF`（官方 wheel 同态不含；Python 面不受影响） | Python SWIG 面；如需可开选项重建（未验证） |
| MKL 后端路径 | — | `FAISS_ENABLE_MKL=OFF`（构建环境无 MKL） | OpenBLAS 0.3.34（捆绑，oracle 实证等价） |
| Metal / SVS / ROCm 后端 | — | 平台外（Apple/Intel/AMD 专属，上游默认 OFF） | 无 |
| `faiss_example_external_module` | 1 | 上游教程外部扩展示例，官方 wheel 亦不安装 | 树内 `.swig` 可自构建（示例性质） |
| abi3 / 多 Python 版本 | — | 本包 cp312 版本特定（生态 Python=3.12；官方为 cp310-abi3） | 其他版本需重建（CMake 留 SKBUILD_SABI_VERSION 路径） |

注：contrib.torch 运行时为**可选依赖**（torch）——模块在 surface 内、与官方
同态（无 torch 时 import 行为两侧一致），不计入不支持。

## 初判不支持（⏳ 待深挖）

（无。）

## 转支持（⬆️）

（无。）

## 覆盖率计算

- vs 官方面：751 / 751 = **100.0%**（支持 ✅；转支持 0；不支持 0 计入分母）。
- vs 全集：751 / 798 = **94.11%**（不支持 47 = GPU 面）。
- 初判不支持不计入分母（当前为 0）。