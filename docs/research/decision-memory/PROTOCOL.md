# 首轮试验筛选规则

在运行任何候选基准评分前冻结。先用 [21 个方法](CANDIDATES.md) 取得三份独立 ARIS research-review 评审。每人对全部项目给出架构新颖性、方法新颖性、综合试验价值，均为十分制。综合分衡量信息增益、因果识别、可行性和方法增量。以三人综合分中位数至少 7 作为是否值得做最小试验的门槛。新颖性另外列出。评审相互隔离，三个新上下文属于同模型家族。该判断只作初筛。不得以过线替代实验结果。

## 实验胜出条件

比较同一批题、同一指标。按测试问题配对报告两侧修复与退步。相同底层任务合并统计，条件不符时只报描述性数字。原生指标提高且配对区间排除零，多个候选校正后仍成立，才称为有统计支持的初步优势。若同接口强基线已达到相同结果，或消融不能区分关键机制，明确降级为与公开系统的性能差。不得进入论文主结论。没有合规样本的候选报告不可判定。

## 共用约定

- 每项只用开发资料训练和挑选参数，按最强完整基线和等预算朴素实现比较。固定种子 17、43、91 用于必要的训练抽样。精确评分优先。配对报告正确数、修复与退步；同底层问题的重复长度不是独立样本。主要差值用配对区间，多个过线方法的主指标用 Holm 校正。不得因负结果调低门槛。只有超过预先选好的权威基线、方向稳定、没有被适用的同条件强对照解释的结果才推荐深入。试验规模小则标为初筛，尚无精度结论。
- B 组官方 100 样本版 QA2 和 QA3，以 16k 两题种合并为主，4k 复核。同一底层题跨长度归一簇。官方结果文件按可获得性和完整性事先指定 GPT-4-0125-preview 的固定提示，基准原生准确率。预测对齐须核对问题和次序，无法对齐则不声称配对。另比带相同解析权限的强符号程序和同预算消融。和通用模型对比属于跨系统参照，不能替代机制因果证据。若缺失官方预测，不用自造弱模型替代。切分先排除重复的底层训练故事，不读 gold 支持事实。
- M 组原始版本优先 LongMemEval-S，若整文件传输不可用则在评分前改用官方 LoCoMo10 对话检索协议。以会话或对话簇隔离。LongMemEval 固定按问题 ID 排序每五个首项用于开发，剩下测试，去掉证据为空的 abstention。LoCoMo 用前 3 段对话开发、后 7 段测试，非空 evidence 且类别 1–4，全量提问，取前五条。固定 BM25、MiniLM-L6-v2 与二者 RRF，单独报告无压缩上界，固定总条数与预算，查证原生检索评分。不能声称回答正确率。
- T 组先用现有 τ-bench 历史的开发任务确定工具、解析器与边界协议，再在留出的独立任务 ID 使用合法前缀与原工具回放。只比较可完成的终端决策，报告所有排除原因，固定日志不能证明交互式成功率。没有可靠同配置原始基线就报告不可比较。
- 不把人工构造的反事实题当作原生测试题。训练反馈可由独立判分器对复算结果返回，必须单列调用次数和历史访问。运行时仅能使用题目在该时点公开的证据。程序、索引、标志和临时访问成本单报。每项独立评估创新与试验是否值得做。

## 最接近的初查文献

[LongMemEval](https://arxiv.org/abs/2410.10813) · [LoCoMo](https://aclanthology.org/2024.acl-long.747/) · [BABILong](https://github.com/booydar/babilong) · [τ-bench](https://arxiv.org/abs/2406.12045)

[PAIR](https://arxiv.org/abs/2609.36526) · [MemCredit](https://arxiv.org/abs/2611.15600) · [RECAP](https://arxiv.org/abs/2611.31258) · [MemMA](https://arxiv.org/abs/2603.18718) · [Supersede](https://arxiv.org/abs/2606.27472) · [VERGE-Mem](https://arxiv.org/abs/2612.27839) · [Query-Conditioned Memory Compilation](https://arxiv.org/abs/2610.23313) · [Relevance Is Not Sufficiency](https://arxiv.org/abs/2610.09348) · [Angluin](https://doi.org/10.1016/0890-5401(87)90052-6) · [Conditional Membership](https://arxiv.org/abs/2610.16610) · [Sparse GF(2) testing](https://arxiv.org/abs/0805.1765)。

## 实现前锁定

- BABILong 使用作者发布的 [100 题版](https://huggingface.co/datasets/RMT-team/babilong/tree/ee0d588794c7ac098062ee0d247c733d62e94fe2/data)、[独立训练版](https://huggingface.co/datasets/RMT-team/babilong-train-5k-samples/tree/b3513ef7c25c54ce706054530d47668c532019d6/data)、[GPT-4 同提示四组原始预测](https://huggingface.co/datasets/RMT-team/babilong_evals/tree/0121bf563ee62de9e75ecb4eb0fe4eaebab2b357/openai/gpt-4-0125-preview) 和[原作者 compare_answers](https://github.com/booydar/babilong/blob/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong/metrics.py)。提示包含 instruction、examples、post_prompt。历史预测没有原文校验字段，严格区分发布版和本地同输入重跑。
- LongMemEval 使用[官方 cleaned 数据](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)和[原生检索评测](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/eval_utils.py)。若切到 [LoCoMo](https://github.com/snap-research/locomo)，使用[作者脚本](https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py)的对话证据召回定义。不可用问答正确率命名检索指标。
- τ-bench 只在[官方历史环境](https://github.com/sierra-research/tau-bench)上采用可验证的数据库目标和合法后续。已有的合成变体不进入测试。
