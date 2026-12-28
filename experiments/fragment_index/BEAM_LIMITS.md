# BEAM 100K 消息级切点可达性

这是 [BEAM 消息级评测](BEAM.md) 评分后的补充诊断。固定文本、向量、量化、
混合分数和同分时的原消息顺序，只允许独立改变每条消息内部的合法切点。
每题可以为同一消息选不同切点，因此逐题最优值是共享写入策略的上界。
引用只用于诊断，不能用于训练或选择切点。全中指前五条消息覆盖全部引用。

在 AgentMem 根目录完成 `beam score` 后运行下列命令。第一个命令仅跑合成测试。
第二个命令使用预测时的 Python 和 NumPy 复算分数，指定的另一解释器仅在内存中
传回 `beam_data.load(annotate=True, unit="message")` 结果。同环境装有 pyarrow 时
可省略 `--reference-python` 及其参数。

```powershell
python -B -m unittest discover -s tests -p test_fragment_beam_limits.py -v
python -B -m experiments.fragment_index.beam_limits --reference-python "$HOME/miniconda3/envs/llm-project/python.exe"
```

脚本先校验训练、预测和向量缓存的摘要及输入顺序。20 条对话共 5,732 条消息，
每条对话调用一次 `index.alternatives`，让其全部问题共享候选。等分和七个 W3
系列写入器逐题核对前五名及其顺序，含引用无法映射的 46 题，共 3,200 次。
两种基准的零编辑题数还须和原评分一致。通过检查后仅写入汇总文件
`.aris/fragment37/beam/limits.json`。

| 字段 | 统计口径 |
| --- | --- |
| `all` / `at_most_five` | 可映射的 354 题 / 其中引用不超过五条的 304 题 |
| `all_choices_succeed` / `all_choices_fail` / `variable` | 所有切点组合均全中 / 均失败 / 有成有败。三项互斥，合计为组内题数 |
| `min_edits` | 分别从等分和 W3 出发，按全中所需的最少改动消息数计题。0 为原本全中，`impossible` 为无解 |
| `repairs_by_side` | 只计原本失败且有解的题。仅升证据可修复记为 `promote`，仅降干扰可修复记为 `suppress`，两种单侧方案都可行记为 `either`，必须两侧都改记为 `need_both` |

单侧可修复总数分别为 `promote + either` 与 `suppress + either`。单侧方案无需达到
最少编辑数。引用超过五条的 50 题受返回条数限制，必在 `all_choices_fail` 内。
算法及证明见 [单题切点可达性](LIMITS.md)。
