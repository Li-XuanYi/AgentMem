# 读取决策实验复现

[研究结论](../../docs/research/delivery-credit/) · [原定协议](PLAN.md) · [评分口径](SCORE.md) · [结果](results/)

## 输入与运行

从 AgentMem 根目录运行。沿用[上一轮数据与两个 Python 环境](../fragment_index/README.md)，使用相同路径的 LoCoMo、LongMemEval-S cleaned、作者评测脚本、BEAM 100K 和本地 all-MiniLM-L6-v2。另将[作者 run_retrieval.py](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/run_retrieval.py) 置于 `.aris/lme-prep/run_retrieval.py`，SHA-256 见 [score.py](score.py)。将[指定版本 MS MARCO MiniLM-L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) 的六个指定文件放入 `.aris/delivery38/msmarco/`，由 [cross.py](cross.py) 逐个核验。使用本地 safetensors。脚本不下载或分发数据和权重。请在独立副本运行避免覆盖历史缓存。

编码环境为 Python 3.10、Torch 2.10.0 CPU、transformers 4.42.4、NumPy 1.26.4 和 pyarrow 23.0.1。统计环境为 Python 3.14、NumPy 2.4.2、SciPy 1.17.1、scikit-learn 1.8.0 和 rank-bm25 0.2.2。命令中 python 为统计环境，$encoder 指向编码环境的 Python 解释器。设置 PYTHONPATH 包含 src。按顺序执行以下 PowerShell 命令，任何一步退出码非零时须先解决对应错误。

~~~powershell
$env:PYTHONPATH='src'
$env:PYTHONHASHSEED='0'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='7'
$env:OMP_NUM_THREADS='7'
& $encoder -B -m experiments.delivery_credit.inputs
python -B -m experiments.delivery_credit.pool
& $encoder -B -m experiments.delivery_credit.cross
python -B -m experiments.delivery_credit.run fit
python -B -m experiments.delivery_credit.run predict
& $encoder -B -m experiments.delivery_credit.references
python -B -m experiments.delivery_credit.run score
python -B -m experiments.delivery_credit.audit
~~~

本轮 CPU 对 107,940 种输入做了双编码，对 120,730 种查询与原文对做了交叉编码。每对至多 512 个子词，12,198 对达到上限。三组原始数据及缓存按实际访问和数组计费见 [costs.json](results/costs.json)。LongMemEval-S 的 500 份历史含 30,768,195 B 原文，另有 47,007,744 B 的 int8 向量、983,328 B 偏移量、95,468 B 分组长度。BM25 全文访问、Python 运行内存和固定模型另计。前 50 条配对输入的原文量为 7,298,464 B。交付预算没有覆盖这些环节。

## 证明和离线审计

[精确树](OPTIMAL.md)仅用标准库。[BABILong](BABI_CHECK.md)复用[故事数据及作者评分](../decision_memory/story/README.md)。[CATCH-Compose](CATCH_CHECK.md)复用[原来的只读数据](../credit_tests/READOUT.md)，路径为 `.aris/catch36data/data`，文件清单见 [seals.json](../credit_tests/catch_run/seals.json)。两组均先计算原读器在各可见子集上的判定，恢复算法每次只能询问一个布尔值。对话、标注和逐题结果均留在本地。

~~~powershell
python -B -m experiments.delivery_credit.optimal
python -B -m experiments.delivery_credit.babi_check
& $encoder -B -m experiments.delivery_credit.catch_check
& $encoder -B -m experiments.delivery_credit.mask_check
& $encoder -B -m experiments.delivery_credit.many_check
python -B -m experiments.delivery_credit.export
python -B -m unittest discover -s tests -p 'test_delivery*.py' -v
~~~

[导出](export.py)先校验训练、预测、评分三份摘要，再写出九份汇总，其中 [LongMemEval](results/lme.json) 和 [BEAM](results/beam.json) 的 by_budget 每项依次为全中数、累计实际交付字节。displacements 为事后换入、换出诊断。位置变化分组不参与模型选择。其余结果包括[成本与训练](results/costs.json)、[离线核查](results/audit.json)、[精确树](results/exact.json)、[BABILong](results/babi.json)、[CATCH](results/catch.json)、[一条隐藏](results/mask.json)和[多条隐藏](results/many.json)。

## 运行时修正

最初评分在检查作者轮次编号时提前停止，尚未产生任何成绩。500 题中有 13 题存在重复干扰项编号，包含 11 道有证据的非拒答题。所有问题的正例编号均唯一，且位置与 has_answer 一致。保留原文字节、次序和重复位置，只校验正例编号的唯一性，并增加回归测试。重新拟合和预测后 900 题、21 种方法的预测文件与修正前逐字节相同，SHA-256 为 `98b397ee076969752a5b1d95f6aeaffa796b859c3b07dde2a94ea7e22348712d`。随后执行原作者评分并独立核对 8,799 次，500 题的 BM25 前五与作者实现逐一相同。

另一次错误发生在评分后的 BEAM 审计。仅读取了评估输入返回值中的问题列表后，重新执行 audit，未改模型、预测或评分。涉及本地数据和第三方依赖的测试在无依赖环境中会跳过。
