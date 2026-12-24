# mars/ 目录说明

本目录承载 faiss-mars 移植项目的全部新增文件（上游源码树保持原始结构，不重组）。
维护规范见 `mars-hpcc-github` 技能 §6A；构建/验证方法论见 `mars-hpcc-offline-build`；
项目专属约定见 `mars-hpcc-faiss` 技能。与仓库根目录的分工：

| 文件 | 职责 |
|---|---|
| 根 `README.md` / `README_CN.md` | 仓库门面（十节结构，面向用户；禁 SDK 版本号） |
| 根 `AGENTS.md` | 约束/条件/过程描述、验证状态、审计记录（仓内 mars 版本标识唯一载体） |
| 根 `COVERAGE.md` | 覆盖率报告（索引/API/cuvs 替代矩阵，机器可读产物在 `coverage/`） |
| 本目录 | 移植工程文件：文档/测试/基准/示例/脚本 |

## 子目录与文件

| 路径 | 内容 |
|---|---|
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 只留代码块） |
| `ENV.md` | 真机环境快照（OS/工具链/SDK/依赖来源；无 IP/凭据） |
| `PERF.md` | 性能基准与优化台账（CPU 路线：绝对值 + 测试条件） |
| `PROMPT.md` | 完整提示词（README「提示词」节入口） |
| `README.orig.md` | 上游 README 备份（faiss v1.16.1 原文） |
| `requirements.txt` | 运行依赖（单一事实源） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK |
| `reports/` | 测试报告与覆盖率清单（四态：支持✅/不支持❌/初判⏳/转支持⬆️） |
| `benchmarks/` | 性能基准脚本 + 原始结果数据（`results/`） |
| `samples/` | Demo 案例（一案例一文件夹：入口/结果/README） |
| `tests/` | 功能测试代码（`run_all.sh` 一键运行；`results/` 为运行产物） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装）等 |

## 维护技能

- `mars-hpcc-github` —— 目录结构/README/AGENTS/发布规范（总规范）。
- `mars-hpcc-offline-build` —— 离线真机 venv 编译运行方法论。
- `mars-hpcc-faiss` —— 本项目专属约定（构建口径/验证双轨/已知坑）。
- `mars-hpcc-audit` —— 推送前红线审计门禁。

（技能为本地资产，不随仓推送，仅列名。）