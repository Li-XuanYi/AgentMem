# D1、D2 冻结预测的评分约定

本约定在本轮成绩可见前固定。[候选方案](../../docs/research/delivery-credit/CANDIDATES.md)只在 LoCoMo 训练。目标语料曾用于其他实验，以下比较均属探索性验证。评分器只读冻结后的前五名和本地评测材料，返回汇总数据。

## 输入和计分单位

- 调用 `score.evaluate(split, packets, predictions, controls)`。按输入包顺序，再按包内问题顺序展开。每题每种方法提交五个有序、互异、从零起算的包内原文位置。先核查所有题的预测，含不进入分母的题。必须有 `bm25`、`minilm`、`rrf`、`cross`、`d1`、`d2` 及预先给定的机制对照。各题方法集合一致。评分器无法由前五名反推前 50 名，候选池限制由检索端保证。
- 逐包核验原文、问题、顺序和每组发言数 `lengths`。字节数单独从原文计算。LongMemEval-S 按原文件顺序读取 500 包，每包一题，组为会话，发言为用户轮。BEAM 100K 按原文件顺序读取 20 包，每包 20 题，组为单条消息，包含双方发言。
- LongMemEval-S 使用与[前轮](../fragment_index/SCORE.md)相同的 cleaned S 和固定题号。先按全量题号排序，零起算序号模 5 非零的 400 题中移除 24 道拒答和 42 道无用户证据题，留下主集 `test` 的 334 题。全量移除 30 道拒答和 51 道无用户证据题，留下 `official` 的 419 题。两者重叠。会话级分组只核对入选题号，本轮所有指标按用户轮计算。
- 对每个会话执行作者 `run_retrieval.py` 中的 `process_item_flat_index(..., "turn", ...)`。保留完整会话内从 1 起算的轮号，答案会话中未标注为证据的用户轮将 `answer` 替换为 `noans`。核对返回的证据位置与用户轮 `has_answer` 标记。逐题逐方法调用作者 `longmem_eval.py` 的 `evaluate_retrieval(k=5)`，独立按位置复核 Recall_any、Recall_all 和 NDCG，绝对误差至多 1e-12。作者的前两名折扣都为 1。输入、作者索引函数所在文件及评分器均核验 SHA-256。
- BEAM 按[既有引用规则](../fragment_index/BEAM.md)使用 `beam_data.load(annotate=True, unit="message")` 或其本地等价导出。检查 5,732 条消息和 400 个问题，46 道引用不完整或缺失的题不计分。其余 354 题为该诊断的 `test`，共 1,093 个题内去重的目标位置，50 题超过五条。只衡量消息引用覆盖，不能据此推断原生问答成绩。

## 交付指标

主指标为 LongMemEval-S 334 题作者原生 turn Recall_all@5，即前五条覆盖全部标记的题占比。各方法同时报告命中任意证据的比例、NDCG 和返回字节。BEAM 沿用相同的位置指标。超出五条、超出预算、候选缺失的失败都保留。

在前五条内另报 1,024、2,048、4,096、8,192 B，重点报告 4,096 B。依序发送能容纳的最长完整前缀，相邻原文间加一个 LF（1 B），首尾无额外字节。按 UTF-8 计量，保留原空白。恰好达到上限可发送，第一条装不下即返回空串，后续遇到装不下的条目也立即停止。所有题都按实际交付量计费，集齐证据后仍然继续发送至限制。每档报告全中题数、比例及返回字节。

各题集单列多证据（至少两条）、超过三条、至多五条，以及发言长度变异系数低、高两组。只提供前五名，故用每题所在包全部历史发言的 UTF-8 字节长度计算总体标准差除以均值，均值为零时计零。以该题集按题计算的中位数为界，等于中位数归低组。各分组可重叠，仅用于描述。

## 配对比较

仅在主集 334 题无字节限制的 Recall_all@5 进行两组检验。D1、D2 各自对 `cross`，两项合做一次 Holm 校正。按传入 `controls` 的两组机制对照合做另一次 Holm 校正。校正族互相分开。保留双侧原始 p 值、校正值和差异方向。对 BM25、MiniLM 和 RRF 的配对、各预算配对及 BEAM 对话级配对只作诊断。

采用 `benchmark.paired`。按题计算方法减对照的全中率差、修复和退步数。LongMemEval-S 以共享任意证据用户轮文本的连通分量为簇，文本用 Unicode casefold 并合并空白。BEAM 按 20 条对话聚类。按簇有放回重抽 10,000 次，种子 17，每次以抽到的题数为分母，取 2.5% 和 97.5% 分位数作为单项区间。按簇整体翻转符号，卷积求精确双侧 p 值。共享背景可能带来额外相关性。

## 输出

`test[method]` 和 LongMemEval-S 的 `official[method]` 含 `n`、`correct`、`all`、`any`、`ndcg`、`bytes_mean`、`bytes_total`，以及按字节数字符串索引的 `budgets`。分组见 `subsets[cohort]`。无字节限制的配对见 `pairs[method][control]`，预算配对见 `budget_pairs[budget][method][control]`。仅主集另有 `primary[method]` 和 `mechanism[method][control]`。汇总不包含逐题文本、标识、标注或排序。

在仓库根目录运行 `python -B -m unittest discover -s tests -p test_delivery_score.py -v` 检查合成数据。缺少 NumPy、SciPy 或 scikit-learn 时跳过，涉及本地作者脚本的测试另行检查文件是否可用。
