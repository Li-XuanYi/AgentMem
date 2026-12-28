# 单次替换实验复现

[结论与限制](../../docs/research/exchange/) · [预先固定的比较](PLAN.md) · [评分与评审](../../docs/research/exchange/REVIEWS.md)

在仓库根目录使用[上轮统计环境及本地缓存](../delivery_credit/README.md)。先完成该文档的 inputs、pool、cross、run fit、run predict、references。保留相对路径和原始文件摘要。使用 Python 3.14，NumPy、SciPy 和上轮存档的排序环境。将[LoCoMo 作者评测程序](https://github.com/snap-research/locomo/blob/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/task_eval/evaluation.py)放到 `.aris/lme-prep/locomo_eval.py`。程序逐文件核验。公开仓库不分发原始数据、模型、逐题分数、文本或证据编号。

~~~powershell
$env:PYTHONPATH='src'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONHASHSEED='0'
python -B -m experiments.exchange.design
python -B -m experiments.exchange.run fit
python -B -m experiments.exchange.run predict
python -B -m experiments.exchange.run validate
python -B -m experiments.exchange.run score
python -B -m experiments.exchange.native
python -B -m experiments.exchange.audit
python -B -m experiments.exchange.export
python -B -m unittest discover -s tests -p 'test_exchange*.py' -v
~~~

取上轮相同候选顺序，所有目标的问题和文本特征仅在当前包内计算。主实验未新增编码器调用，额外访问原文构造词袋，复用缓存的向量和单项分数。校验原版的 900 份跨编码器前五结果。所有学得参数冻结后先对两套目标做全预测，评分入口校验源文件、模型和预测摘要，再调用两套评估。用每题所有 15 种合法结果的分数查表，LongMemEval-S 作者评分核验 6,285 次。预定留出验证和真实目标评分相互独立。源码事后若更改，需从所属阶段重跑。LoCoMo 的追加核查用固定提交的原始证据召回分支计算 22,905 次，未运行答案 F1、未生成答案。另对原始证据 ID 独立重算。两套验证报告的四种共同模型全中数逐折一致。

## 成本、限制和输出

实际部署只需给保留第 4 或第 5 项的两个情形各打八个分。每题两行监督时只有 175/1,527 题提供可区分的信用。用前八项扩展出 70 种保留集合后为 695 题。此时共 106,890 行，26,050 行恰有一个可行末项，21,910 行已有全部证据，58,930 行加谁都不够。若逐行从外部索取反馈要 962,010 问，按问题内相同可见集合去重后需 619,962 问，累计 2,992,920 个位置。实际只使用原始标注在本地模拟。训练标签未降成本。

J1 有 20 个拟合系数，条件于有区别的行训练时，每题权重在其可区别行中均分。直接净差使用非凸的同容量损失，记录一次零初始化拟合，优化器收敛不能保证全局最优。J2 的非负覆盖与扣除背景的连接系数分别为 2.9244 和 0.0805。J2 只用可区别行，两个系数有效。它的直接净差对照使用全部行和同一对候选特征，另有六个非负的无区别类别系数。只有 J1 与其直接净差对照匹配了有效参数量和训练行。保留项与背景在三维标准化特征中的距离中位数在 LoCoMo、LongMemEval-S 和 BEAM 分别为 2.05、2.91、1.81，说明最近的匹配仍可能相差很大。相邻关系在 BEAM 的单消息组中不会命中。实际交付字节和上游访问分列，未计算生产端运行内存。模型训练、摘要及匹配距离见 [training.json](results/training.json)。

- [source.json](results/source.json) 中 recall 为作者逐题证据比例的均值。correct 是完整取回证据的题数。额外逐折两侧符号翻转为事后分析，十折共享训练数据。prespecified 只含提前列出的四种留出比较。
- [lme.json](results/lme.json) 和 [beam.json](results/beam.json) 中 budgets 依次为全中数、实际累计字节。forced 各档依次为交换题数、全中、修复和退步。same_incoming 在原方法选择的同一换入项下比较被换出者，methods 下依次为全中、修复和退步。只在主集做预设检验。
- [funnel.json](results/funnel.json) 分开统计允许动作能否修复、实际提议有无用、实际放行和换出损失。实现用集合差独立于主评分器重建成败表，并和训练留出、目标结果逐法核对。
