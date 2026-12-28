# C1 在 CATCH-Compose 的结果

**Fresh 的原定读器全部弃答，主比较没有检出优势。** C1 相对 sliding_window_16k 修复 0 对、退步 0 对。只给必要证据和规则也无法完成 Fresh。原写入器另有逗号分列与末行识别问题，原来的行数和边数不能解释成真实条件结构。以下保留原封存结果，须结合[格式审计与重跑](../READOUT.md)阅读。两次执行中，移除动作过滤均未改变 C1 的最终保留结果。

## 两组分别计分

每组 160 对、320 条轨迹、56 个独立来源簇。PCS 计同时答对两个变体状态与动作的对数。“齐全”要求两侧都保留全部必要事件与规则，只是定位诊断。各行 Fresh 均为 320 次结构有效的弃答，所有正式方法的两个分组共 5,120 次输出，全部结构有效。Source-Native 首条见过格式，整组只作开发诊断。

| 时机 | 方法 | Fresh PCS | Fresh 齐全 | Source-Native PCS | Source-Native 齐全 | Source-Native 弃答数 |
|---|---|---:|---:|---:|---:|---:|
| 提交前 | C1 | 0 | 158 | 137 | 160 | 28 |
| 提交前 | coverage | 0 | 158 | 137 | 160 | 28 |
| 提交前 | table_lexical | 0 | 160 | 137 | 160 | 28 |
| 提交前 | head_tail | 0 | 56 | 54 | 60 | 206 |
| 提交前 | sliding_window_16k | 0 | 0 | 0 | 0 | 320 |
| 提交前 | plain_window | 0 | 0 | 0 | 0 | 320 |
| 见问题后查全历史 | rank_bm25_okapi | 0 | 22 | 136 | 159 | 30 |
| 见问题后查全历史 | lexical_single_shot | 0 | 24 | 131 | 154 | 38 |
| 评分后诊断 | 必要证据加规则 | 0 | 160 | 139 | 160 | 31 |

- **动作过滤退化。** 原解析器在 Fresh 和 Source-Native 分别计入 13,512 和 5,056 个行对，全部给出不同动作。Fresh 修正后实际只有 5,056 对单条件变化。因此 [C1 与 coverage](../catch_policy/PLAN.md) 在每个检查点比较同样的边。两组各有 0/320 条变体的最终事件集合、文本或预测发生变化。相对 table_lexical，有 80/320 和 234/320 条变体变更最终保留集合，输出变化各 0 条。Fresh 上 C1 少保全 2 对。
- **窗口缺失规则。** 两种窗口在两个分组都未能对任何一对同时保留规则。读器要求从提交文本中还原原表，窗口弃答受此限制。Source-Native 的成绩反映保留早期规则与证据对这个固定读器的帮助，简单表词法也取得 137 对。不能据此把差异归功于动作过滤。
- **Fresh 失败位置。** C1 的 320 条预测里，所有状态字段都返回空值。Source-Native 没有任何一条 C1 预测出现所有字段都为空的情况。Fresh 的问题已经出现在状态提取环节，无法仅靠更换末端动作映射来修复。这个比较未把语义难度、别名和背景来源的影响逐项分离。
- **主比较与不确定性。** 依照[运行前计划](PLAN.md)，以官方 cluster_id 为单位，核实与 core_id 一一对应。每次有放回抽取 56 个整簇，保留簇内所有对，以总对数作分母。用种子 20260723 重采样 10,000 次，报告配对差的 95% 百分位区间，簇内差值求和后做双侧精确符号置换。Fresh 上四项比较均为 0 个百分点、区间 [0, 0]、原始与 Holm 调整 p 均为 1。没有任何非零差异簇，退化区间不能证明方法等效。

Source-Native 上的补充差值以百分点为单位，方向均为 C1 减对照。各项推断仅作诊断。

| 对照 | 修复 / 退步 | 差值及 95% 区间 | 原始 p | Holm p |
|---|---:|---:|---:|---:|
| sliding_window_16k | 137 / 0 | +85.63 [77.64, 92.64] | 2.22e-16 | 8.88e-16 |
| coverage | 0 / 0 | 0 [0, 0] | 1 | 1 |
| table_lexical | 0 / 0 | 0 [0, 0] | 1 | 1 |
| head_tail | 83 / 0 | +51.88 [43.67, 59.87] | 1.42e-14 | 4.26e-14 |

## 复现和核验

使用 [CATCH 公开数据](https://huggingface.co/datasets/DexterChan/CATCH) 的脱敏版本，按 [作者窗口及词法算法](https://github.com/Deeeeex/CATCH-Bench/blob/febc9e88d9e9802281ef59cfd57cc4998298ac20/src/catch_bench/baselines.py)、[BM25 适配器](https://github.com/Deeeeex/CATCH-Bench/blob/febc9e88d9e9802281ef59cfd57cc4998298ac20/src/catch_bench/external.py)、[输出合约](https://github.com/Deeeeex/CATCH-Bench/blob/febc9e88d9e9802281ef59cfd57cc4998298ac20/src/catch_bench/contract.py) 和[评分定义](https://github.com/Deeeeex/CATCH-Bench/blob/febc9e88d9e9802281ef59cfd57cc4998298ac20/src/catch_bench/score.py) 独立实现。三条作者基线以含事件头的格式计费，再为所有方法向[同一离线读器](../catch_reader/PLAN.md)提供按换行拼接的事件原文。plain_window 是按原文计费的补充对照。BM25 用 rank-bm25 0.2.2，按非末项含分隔符、末项不含分隔符的方式加速装包，并对每条最终文本重新精确计数。最高 16,384 token。未执行作者代码，未进行与官方程序逐项一致性认证，未调用论文中的大模型。

在 AgentMem 根目录执行。需要 Python 3.10.20、numpy 1.26.4、pyarrow 23.0.1、tiktoken 0.12.0、rank-bm25 0.2.2 和本地 o200k_base 缓存。以新的工作目录副本重跑，避免覆盖已有封存。把公开 parquet 按 trajectories、probes、scoring 原目录结构放在 `.aris/catch36data/data`，首次实验分阶段提供，完成 predict 后才获取 scoring。

```powershell
$env:PYTHONHASHSEED = '0'
$env:TIKTOKEN_CACHE_DIR = (Resolve-Path .aris/o200k36).Path
python -m experiments.credit_tests.catch_run.runner commit --workers 10
python -m experiments.credit_tests.catch_run.runner predict --workers 10
python -m experiments.credit_tests.catch_run.runner score
python -m unittest discover -s tests -p test_credit_runner.py -v
```

[seals.json](seals.json) 给出两阶段的原始清单、SHA-256、代码与输入摘要、运行环境和耗时。[metrics.json](metrics.json) 包含聚合计数、覆盖、预算、簇统计量和对照结果。先核对 commit 和 predict 文件的摘要，再以这两份清单核对所有输入。重跑时清单包含新的时间与耗时，应比较 files 中两组 JSONL 摘要。两阶段在独立进程中运行，摘要提供完整性检查，不能独自证明数据获取时间。原始轨迹、预测和标签只在本地忽略目录中保存。

合成测试覆盖输出有效性、缺失或错误、配对完整性、双侧置换枚举、Holm 调整、后缀边界与 BM25 逐次拼接计费。另用全部 5,120 条结构有效的封存结果，直接比较动作、完整状态和执行决定，按两侧同时正确计数，和主评分的 16 个 PCS 计数逐一相符。

```powershell
Get-FileHash -Algorithm SHA256 .aris/catch36run/commit.json,.aris/catch36run/predict.json
python -c "from experiments.credit_tests.catch_run.runner import verify; verify('commit'); verify('predict')"
```
