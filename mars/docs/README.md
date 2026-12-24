# docs/ 文档索引

| 文件 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化：日期/基线/SDK/适配/验证/分支）+ 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→状态）+ 初判不支持登记 |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游的差异清单（唯一树内适配：dd 块 `-mavx512fp16` 能力探测剥离） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main/tag 新版本追踪（同步/取舍/对拍结论） |
| [../../docs/upstream-agents.md](../../docs/upstream-agents.md) | 上游 agent 指南（仓内 `docs/`，移存，仅供上游贡献参考） |

覆盖率清单（四态）在 `mars/reports/`：
[ops-coverage.md](../reports/ops-coverage.md)（索引/算法面）、
[api-coverage.md](../reports/api-coverage.md)（函数 API 面）。