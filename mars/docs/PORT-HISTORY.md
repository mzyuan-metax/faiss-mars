# PORT-HISTORY — 版本移植记录

## 版本移植表

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-23 | faiss v1.16.1（commit 44f29b1） | 3.10.2.6 | 唯一树内适配=`faiss/CMakeLists.txt` dd 块 `-mavx512fp16` 能力探测剥离（PORT-DIFF §1）；构建编排 `build_mars.sh`（GPU=OFF + dd + OpenBLAS 捆绑） | 无（CPU 路线；dd 运行时 SIMD dispatch 为上游机制，本机分派 AVX512_SPR 级） | Track A 12/12 PASS（stderr 0 字节）；Track B oracle 4/4 PASS（labels 100% 全等、ivfflat/hnsw/ivfpq 距离逐位一致、flat rel 3.7e-7）；API 751/751=100%；索引 108/108 | main + 1.16.1 / tag v1.16.1 |
| 2026-12-25 | 同上（复核，无代码改动） | 3.10.2.6 | 无源码改动；新增 `mars/tests/`（run_all.sh + test_dd_dispatch.py）、`mars/` §6A 目录体系、基准与 samples | 基准实测（PERF.md：100k×128 四索引 QPS/延迟/recall 绝对值） | 全量复核 PASS：runner 全步骤通过（dd dispatch 7/7、Track A 12/12、oracle 4/4、API 100%、索引 108/108） | main + 1.16.1（增量 docs:/test: 提交） |

## 转支持记录（§5A 机制）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （无） | — | — | — | — | — | — |

本项目无「初判不支持→转支持」流转：GPU 索引族为**架构性不兼容定界**
（非初判待深挖项——32-lane warp CUDA kernel 面 + PTX 指令级翻译缺失，
重写=项目级工作量），直接登记为「不支持」并给出替代路径（hcFaiss 厂商包
路线）。若未来 hcFaiss 渠道落地或上游出现 CPU 可译路径，再走转支持流程。

## 反哺去向（§0.10 三类反哺记录）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-faiss` | 功能测试闭环 runner 模式（mars/tests/run_all.sh 六步：env/dd/TrackA/oracle/API/索引）；dd dispatch 可观测面=SIMDConfig SWIG 暴露（has_dynamic_dispatch/get_level_name/set_level/is_simd_level_available——`supported_simd_levels` 是 SWIG property 不能直接 int()）；gcc<12 `-mavx512fp16` 探测剥离结论复核通过 |
| 2026-12-25 | ③ 项目规范建议 | `mars-hpcc-github`（仅记录） | 无新规范建议（本项目按 §5A/§6A 既有规范执行） |

（技能稿落点：`/home/yuanmingzhuo/dsh-space/faiss-mars-work/skill-update-SKILL.md`，
双写由 lead 执行——先 `mars-hpcc-agents/skills/` 权威源、再 `~/.dsh/skills/`。）