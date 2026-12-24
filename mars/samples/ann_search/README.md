# 案例：ann_search — 精确 vs IVF vs HNSW 相似度搜索对比

## 运行

```bash
# 在装有 faiss-mars wheel 的 venv 内（真机测试 venv 口径）
python demo.py
# 共享机建议限核：taskset -c 0-7 nice -n 10 python demo.py
```

- 输入数据：脚本内合成（mixture-of-gaussians，64 簇；nbase=50,000 × d=128，
  nq=1,000，k=10，seed=20261225）——无需外部数据文件。
- 输出：`results.json`（本目录内为 2026-12-25 真机运行真实结果）。

## 预期输出（2026-12-25 真机实测，8 线程 / taskset -c 0-7）

| 索引 | 类型/参数 | QPS | recall@10 |
|---|---|---|---|
| IndexFlatL2 | 精确 | 38,250 | 1.0（真值） |
| IndexIVFFlat | nlist=256, nprobe=16 | 126,038 | 0.9986 |
| IndexHNSWFlat | M=32, efConstruction=200, efSearch=64 | 167,205 | 0.9859 |

判读：近似索引在聚类数据上以少量召回损失换 3-4× 吞吐；recall 以 IndexFlatL2
精确搜索为真值基准。数值随核绑定/负载状态浮动（共享机），趋势稳定。

## 覆盖的功能面

- 精确搜索（IndexFlatL2）与暴力真值一致性；
- IVF 粗量化 + nprobe 调优（IndexIVFFlat）；
- HNSW 图索引 + efSearch 调优（IndexHNSWFlat）；
- 序列化无关的纯内存工作流（add/train/search）；
- `faiss.omp_set_num_threads` 线程控制。