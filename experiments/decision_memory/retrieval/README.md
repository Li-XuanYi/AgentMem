# LongMemEval-S 的会话证据检索

[预先固定的方案](PLAN.md) 给出了指标、参数与训练边界。[试验记录](RESULTS.md) 说明本轮覆盖与结果。整个流程只比较检索结果。模型不会生成问答或取得回答分数。

从 AgentMem 根目录运行。Python 3.11 或更高，安装项目的 studies 依赖和 rank-bm25 0.2.2。可将后者仅安装到 .aris/pilot35m/deps。下载的数据、模型、缓存和作者代码均保存在本地，不需要提交。

| 输入 | 本地位置及校验方式 |
|---|---|
| [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) | `.aris/longmemeval/longmemeval_s_cleaned.json`，脚本检查 LFS SHA256 |
| [原生评分](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/eval_utils.py) | 保存为 .aris/lme-prep/longmem_eval.py，SHA256 c98b8d1096877a15aa755c9de44fe33c195298466a2eb6f3c0f9f6bde8c72349 |
| [作者检索代码](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/run_retrieval.py) | 保存为 .aris/lme-prep/run_retrieval.py，仅复核时用，SHA256 efd7fc5969a904717741fadca3c7dc73611ddbb2aaf3ef33117ebb6943b3e346 |
| [MiniLM 缓存生成程序](../dense/minilm.py) | .aris/pilot35dense/scores.json 按问题 ID 存原候选顺序的分数列表。scores.meta.json 须包含 input_sha256 和 scores_sha256 |

MiniLM 缓存可在装有 torch 和 transformers 的环境中运行 `python -B experiments/decision_memory/dense/minilm.py` 生成。本轮使用 all-MiniLM-L6-v2 版本 1110a243fdf4706b3f48f1d95db1a4f5529b4d41，分数文件 SHA256 为 0e797e611d513b3cbd10201e06b041017b633373a28e162df1b476101fbaaec6。检索脚本使用 NumPy 2.4.2、SciPy 1.17.1、scikit-learn 1.8.0。

```powershell
python -B -m experiments.decision_memory.retrieval.run --prepare
python -B -m experiments.decision_memory.retrieval.verify
python -B -m experiments.decision_memory.retrieval.run --resume
python -B -m pytest -q -p no:cacheprovider tests/test_decision_retrieval.py
```

也可省略 --prepare 和 --resume 一次性运行 run 模块。验证模块直接使用已校验的作者脚本中的 process_item_flat_index 和 run_flat_retrieval 两个函数，比较所有样本的预处理和入组题的完整 BM25 顺序。主运行调用作者的 evaluate_retrieval，并同本地实现逐题复核。NumPy 2 删除了 asfarray，仅在评分模块内部用 asarray(dtype=float) 实现旧接口。

.aris/pilot35m 下的 lexical.json 是可复用的中间结果，development.json 在评测留出题之前保存，predictions.json 用于复核前五的位置和分数，summary.json 保存汇总和配对结果，author_check.json 保存原函数核对数。缓存和题号只在编排与审计层使用，模型参数只包含词类效用和全局系数。M1 的数值指纹仅作等值匹配。M2 仅用两个端点构造桥，批量计算两两分数后截取每个起点最强的 16 条，与相同顺序的逐点更新等价。方向来自日期时间，时间相同的记录方向为 0。

统计检验按共享证据指纹的连通簇进行。簇内求正确数差，簇间对全部正负号组合做精确双侧检验。区间按簇有放回抽样，对样本数加权得到题均差值。Holm 校正由跨组汇总完成。比较器对照为诊断用途。
