# PROMPT — faiss-mars 完整提示词

> 根 README「提示词」节为精简可复制版；本文件为完整版与约束说明
> （结构化文档，非"技能"——技能是本地会话资产，不随仓推送）。

## 完整提示词（环境检测 → 源码 → 编译 → 安装 → 验证 → Demo）

```text
你在一个 air-gapped 的 Mars HTHPCC 真机上维护 faiss-mars 仓库
（faiss 相似度搜索库的 CPU 路线移植：FAISS_ENABLE_GPU=OFF + dd 运行时
SIMD dispatch + OpenBLAS 捆绑自足 wheel）。请按以下顺序工作：

1. 环境检测：确认 g++ ≥ 11（C++20 + <bit>）、/opt/conda/bin/python3.12、
   离线依赖 wheels 目录（DEPS_DIR）与 OpenBLAS 源码树（OPENBLAS_SRC）就位；
   SDK 版本探测读 /opt/hpcc/Version.txt（注意剥离 "Version:" 前缀）。
2. 获取源码：本仓即移植产物仓库（上游 facebookresearch/faiss v1.16.1
   原样 + 唯一树内适配 = faiss/CMakeLists.txt dd 块 -mavx512fp16 编译器
   能力探测剥离）。真机上以 tar over ssh 同步工作树。
3. 编译：taskset -c 0-7 nice -n 10 bash build_mars.sh（共享机限核降优先级；
   长构建 nohup+detached+轮询）。产物 wheel 在 $BUILD_DIR/dist/。
4. 安装：装专用测试 venv（~/venv-faiss-test），禁装生态主 venv；
   运行依赖 numpy>=1.25 + packaging（mars/requirements.txt）。
5. 验证：bash mars/tests/run_all.sh 一键跑全量（env probe / dd dispatch /
   Track A 绝对验证 / Track B 官方 oracle 对拍 / API surface / 索引面）；
   官方 oracle 对拍需参照 venv（~/venv-faiss-ref 装官方 faiss-cpu）。
   判定口径：Track A 12/12 PASS + stderr 零字节；oracle labels 100% 全等、
   距离 rel err < 1e-4（实际逐位一致/3.7e-7）；API 751/751；索引 108/108。
6. Demo：python mars/samples/ann_search/demo.py（精确 vs IVF vs HNSW
   召回/延迟对比，结果落 results.json）。

约束：
- 零源码语义改动原则——除构建系统层适配外不改上游 C++/SWIG 语义；
- 禁改 GPU 相关面（FAISS_ENABLE_GPU=OFF；GPU 索引族架构性不兼容已定界）；
- 推送前过审计门禁（禁串/GPU 型号/SDK 版本号红线，见 mars-hpcc-github 规范）；
- commit 信息 Conventional、无版本号；文档细节入 AGENTS.md 与 mars/docs/。
```

## 与精简版的关系

根 README「提示词」节只保留上述代码块的可复制子集（环境检测/编译/安装/验证/
Demo 各一行级指令）；本文件补充角色设定、判定口径与约束条款。