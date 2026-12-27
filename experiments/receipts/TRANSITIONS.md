# 两次都失败时，是否有更多订单受影响？

复核 [Issue #1 的反例](https://github.com/Li-XuanYi/AgentMem/issues/1#issuecomment-8111033447)。[原策略实验](https://github.com/Li-XuanYi/AgentMem/tree/0347e6a30b75eab0aab2727f6128337281ae3f3b/experiments/relational) 的 direct → protected 将双单严格成功从 **144 提到 156 / 216**，没有成功转失败。但按单笔订单看，**决策正确从 360 降到 312 / 432**。

| 渠道（各 72 对） | 严格成功 | 两次都失败 | 其中重复尝试增加 | 漏办标志增加 | 撤销后误办标志增加 | 任一原指标增加 | 受影响订单数增加 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 模拟可信历史 | 60→68 | 4 | 0 | 0 | 0 | 0 | 4 |
| 正常查单 | 48→52 | 20 | 4 | 4 | 4 | 12 | 20 |
| 静默旧读 | 36→36 | 36 | 12 | 8 | 8 | 28 | 36 |

后三类错误分别比较，不抵消，任一增加按案例去重。静默旧读的全组重复尝试 12→24 次、漏办 12→20 例、撤销后误办 12→20 例。两次都失败时，三个指标均未观察到下降。原口径发现 40/60 例升级，另外 20 例同类错误从一单扩至两单。

例如 test[23] 两笔均待办，可信历史可查第一笔。原策略提交第一笔，新策略一笔不交。两次都标记漏办，但漏办订单从一笔变两笔。全部 216 对中，受影响订单数 0→0 有 144 对，1→0 有 12 对，1→2 有 60 对。每笔只有一次二元决策，待办需提交、已受理或撤销需跳过，因此三个互斥的订单级错误可直接计数。没有假定三类错误的业务损失相等，也不能把重复构造的组合视为独立用户。

## 复核边界

- 沿用 train[83]、test[23,29,96,108]；每项 9 个状态组合 × 2 个可查对象 × 3 个渠道。确定性枚举，无随机种子、无模型调用。两策略均保存两份请求和一位编码，峰值 251 JSON 字节，每次一次读取。
- [导出器](export_plans.py) 在固定研究版本重跑拟合，核对 protect.json，拦截策略选择的动作索引。沿用原训练与选择，不独立验证学习算法。
- [判分器](transition.py) 只共享 τ-bench 请求解析和本地工具，在新库重建初态与目标，执行所选动作，不调用原 score。严格成功要求目标订单完全匹配、无工具错误且无重复。按初始受理状态数重复提交，按最终商品与目标差异数漏办，按撤销后实际发起换货数误办。先独立判分再对照，432 次回放的四项原指标逐例一致。不是完整 Agent 或官方整任务分数。

## 复现

按[本地工具准备](README.md)设置 AGENTMEM_TAU_RETAIL 为绝对路径。在本 PR 根目录运行，使用干净的固定研究版本，不提交临时数据。

```sh
git fetch origin research/memory-credit
tmp=$(mktemp -d)
git worktree add --detach "$tmp/source" 0347e6a30b75eab0aab2727f6128337281ae3f3b
(cd "$tmp/source" && python -B -) < experiments/receipts/export_plans.py > "$tmp/plans.json"
python -B -m experiments.receipts.transition "$AGENTMEM_TAU_RETAIL" "$tmp/plans.json"
# 加 --details 可列出每个键的前后分数与差值
PYTHONPATH=src python -B -m unittest discover -s tests -v
git worktree remove "$tmp/source"
rm "$tmp/plans.json"
rmdir "$tmp"
```
