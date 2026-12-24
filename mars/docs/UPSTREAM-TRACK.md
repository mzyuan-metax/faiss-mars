# UPSTREAM-TRACK — 上游同步追踪

> 记录官方上游 main/tag 的新版本追踪：同步/取舍/对拍结论。服务 main 跟官方
> main 的长期迭代与版本分支的 tag 移植决策。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-23 | tag v1.16.1（commit 44f29b1） | 基线导入（孤儿单提交）；CPU 路线定界（GPU=OFF） | Track A/B + API/索引覆盖率全通过（COVERAGE.md） | main + 1.16.1 |
| 2026-12-25 | 同上（复核） | 无上游同步——功能测试闭环 + mars/ 目录规范落地，零源码改动 | runner 全步骤 PASS（复核既有结论） | main + 1.16.1 |

## 待追踪事项

- 上游 main 后续版本（1.17.x+）：升级时按 `build_mars.sh` 口径重跑双轨验证
  （Track A/B 为回归门禁）；注意 dd 块 `-mavx512fp16` 适配是否被上游吸收
  （若上游已做编译器能力探测，则 PORT-DIFF §1 适配可移除）。
- faiss-gpu 参照 wheel（138.8 MB）获取后可交叉复核 GPU 面静态提取
  （COVERAGE.md §2.2 遗留项）。