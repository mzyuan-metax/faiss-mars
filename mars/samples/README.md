# samples/ — Demo 案例总述

一案例一文件夹：可运行入口 + 运行结果 + 案例 README。

| 案例 | 说明 | 运行方式 |
|---|---|---|
| [ann_search/](ann_search/) | 精确 vs IVF vs HNSW 相似度搜索对比（召回@10 + 延迟/QPS，聚类数据） | `python mars/samples/ann_search/demo.py`（faiss-mars venv 内） |

运行环境：装有 faiss-mars wheel 的 Python 3.12 venv + numpy（见
`mars/requirements.txt`）。结果文件记录一次真机运行的真实输出
（`results.json` / 案例 README 内摘录）。