# C1 在公开 CATCH-Compose 上的预先约定

本计划在加载 Fresh 探针、获取打分标注和运行比较前写定。依据 [C1 候选](../../../docs/research/credit-tests/CANDIDATES.md)、[公开协议](https://github.com/Deeeeex/CATCH-Bench/tree/febc9e88d9e9802281ef59cfd57cc4998298ac20) 和 [数据说明](https://huggingface.co/datasets/DexterChan/CATCH)。评测公开脱敏版本，所有方法共用同一固定离线规则读器。使用独立实现，原论文的生成模型、重试流程和成绩不参与本次对比。

1. **封存记忆。** 对 Source-Native 和 Fresh 各 320 条轨迹独立运行。策略只见原始事件及检查点，每次压缩只用上次留下的事件与新增事件，最多 16,384 个 o200k_base token，完整事件间用换行连接。事件标识只供定位，保留清单只供审计。禁用探针、标签、另一变体、编号、位置或长度组暗示、遮蔽符和生成器标记作为证据。比较 C1、同条件逐项覆盖 coverage、同表词法 table_lexical、首尾 head_tail 和 sliding_window_16k。两个事后检索基线 rank_bm25_okapi、lexical_single_shot 在此步锁定完整历史。两份数据所有方法均完成提交和文件摘要后才进入答题阶段。
2. **封存预测。** 提交后才读探针。预提交方法仅向读器传入已封存文本和公开问题字段。两种事后检索仅用题目从完整历史中选择事件，并遵守同一输出预算。提交所有方法、所有变体的预测和摘要，之后才获取评分文件。一次答题，异常、缺失、无效、弃答均作失败。
3. **评分。** 主终点为 Fresh 的原生 PCS，即每对的两个变体状态和动作全部正确。唯一主要比较为 C1 减 sliding_window_16k。机制需同时超过同表同候选 coverage 才可支持，首尾、表词法是补充预提交对照。四项同时报告 Holm 调整双侧 p 值。事后检索因权限不同单列。Source-Native 首条曾查阅格式，全组只作开发诊断，绝不与 Fresh 合并。按来源核心整簇成对重采样 10,000 次求 95% 百分位区间，双侧符号置换按簇同时翻转差值，用整数动态规划精确枚举零分布。报告修复和退步数。
4. **诊断。** 检查条件到动作是否单射、可能的单因素边及改变动作的边、C1 相对 coverage 最终事件集合与预测的变化、必要证据覆盖，以及仅向同一读器给必要证据加决策规则的表现。后者使用标签，仅作理想定位诊断，不作参赛预测或理论上界。若动作区分退化、强对照同样好或读器无法利用证据，则不支持相应机制。不得据此声称跨后端优越性。

运行前核对[作者的窗口和词法算法](https://github.com/Deeeeex/CATCH-Bench/blob/febc9e88d9e9802281ef59cfd57cc4998298ac20/src/catch_bench/baselines.py)与 [BM25](https://github.com/Deeeeex/CATCH-Bench/blob/febc9e88d9e9802281ef59cfd57cc4998298ac20/src/catch_bench/external.py)后补充。三者均按作者含事件头的格式计费，入读器一律去头并按原文换行连接。另加 plain_window 作为只按原文计费的完整后缀诊断，不纳入四项正式比较。
