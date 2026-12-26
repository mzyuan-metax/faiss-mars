# mars/tests/gpu — GPU 路线真机对拍测试

> GPU 源码自建路线（warp-64 + cooperative_groups）的验证测试——真机 C++ 对拍
> （CPU 索引 vs GPU 索引），与 CPU wheel runner `mars/tests/run_all.sh` 互补。
> 路线说明见 `mars/GPU.md`；PQ 平局口径见 `mars/docs/KNOWN-ISSUES.md` KI-08。

## 内容

| 文件 | 用途 |
|---|---|
| `gpu_ivf_pqsq_test.cpp` | IVFPQ + IVFSQ 对拍（随机数据严格有序标签门禁 + QT_8bit SQ） |
| `gpu_ivf_pqdiag_test.cpp` | IVFPQ 平局诊断（ordered vs set 对比 + 平局证据，KI-08 取证用） |
| `build_gpu_ivf_pqsq_1161.sh` / `_1100.sh` | 对拍二进制构建（仅链接；1.16.1 链 libfaiss.a，1.10.0 链 libfaiss_gpu.a） |
| `build_gpu_ivf_pqdiag_1161.sh` | 平局诊断构建 |
| `gpu_ivf_pqsq_queue.sh` | 排队执行：flock `.gpu-test.lock` + ht-smi 空闲卡选择 + 结果落盘 |
| `gpu_ivf_pqdiag_run.sh` | 一次性诊断运行（同排队纪律） |

前置：真机 GPU 构建树就绪（`build_mars_gpu.sh` 产物：libfaiss.a / libfaiss_gpu.a +
fa-cuda-kit + OpenBLAS）；脚本内路径以 `$HOME` 为根（构建树/kit 位置见各脚本头部变量）。

## 真机用法

```bash
# 1. 构建（限核口径）
taskset -c 0-7 nice -n 10 bash build_gpu_ivf_pqsq_1161.sh   # LINK_RC=0 即成功
# 2. 排队执行（自动选空闲卡；结果写 gpu_ivf_pqsq_result.log）
nohup setsid bash gpu_ivf_pqsq_queue.sh </dev/null >queue.log 2>&1 &
# 3. 读结果（PASS/FAIL 逐族 + RUN_RC）
```

## 排队纪律（AGENTS.md 真机闭环）

- 轮询不持锁（不阻塞其他任务）；发现空闲卡后取 `~/.gpu-test.lock` 并**复验**再运行；
- ht-smi Process 段判空闲；`CUDA_VISIBLE_DEVICES` 钉到空闲卡；**严禁抢卡**；
- 运行 `timeout` 包裹；进程退出即释放 GPU，ht-smi 复核 `no process found`。

## 2026-12-26 对拍结果（1.16.1 / 1.10.0 双版本一致）

- IVFPQ（随机数据，严格有序标签门禁）：`maxdist_err=7.2e-7` / 0 不匹配 → **PASS**
- IVFSQ（QT_8bit）：`maxdist_err=5.7e-6` / 0 不匹配 → **PASS**
- 结构化数据（sin 滑窗）PQ 平局：距离门禁仍成立（3.8e-6），有序标签/集合为平局组内
  实现相关选取——见 KI-08（非计算错误，随机数据严格门禁 PASS 实证）