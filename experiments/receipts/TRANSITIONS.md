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

## 任务失败后，应该改写请求参数吗？

[复核请求](https://github.com/Li-XuanYi/AgentMem/issues/1#issuecomment-8113310114) · [逐次判分](attribution.py) · [对方的 MERIT 实验](https://github.com/Li-XuanYi/AgentMem/tree/97f87795be07e5893ea6eb591d43e9d594d76ee1/experiments/latebind)

在同一批 216 对里，按**实际发起的每次写调用**记录。跳过没有参数可判，漏办仍由上述成对指标处理。原始策略只决定提交或跳过，提交时参数来自完整请求；所以参数全对属于设计约束，不能据此声称模型学会了参数绑定。

- `parameters_correct`：提案与冻结请求的四个字段是否完全相同，包括订单、原商品、新商品和付款方式。这里都是单商品，按参数值判，不以工具接受为准。
- `executed`：本次调用是否改变了实际写入对象的订单快照，仅适用于此固定工具。另记 `tool_error`；不从报错反推参数错误。
- `target_met_before`：调用前目标订单完整状态是否已等于应有状态。另记 `prior_exchange`（是否已有换货）与 `authorized`（原请求是否未撤销）。撤销后保持不动也满足目标，但没有换过货。已受理请求仍未撤销也不表示可以重复发起。

| 渠道（direct → protected） | 写调用 | 实际改变订单 | 参数对且已换过 | 参数错且已换过 | 撤销后仍写入 |
|---|---:|---:|---:|---:|---:|
| 可信历史 | 36→40 | 36→40 | 0→0 | 0→0 | 0→0 |
| 正常查单 | 48→56 | 48→52 | 0→4 | 0→0 | 12→20 |
| 静默旧读 | 60→72 | 48→48 | 12→24 | 0→0 | 12→24 |

上面的复现命令中，transition 的 `attempts` 给出分渠道汇总；`--details` 的 cases[].attempts 包含两策略各自的事件和零基订单下标。这里“已换过”按操作前状态计，不代表目标商品正确。对同一笔订单更换提案时可传 `replay(..., proposals=..., events=...)`，不影响冻结的历史和目标。

### 判分器对照，非策略自然错误

对 test[23,29,96,108] 的 8 个请求分别做 6 次独立回放。错参取同产品下可用且不同于原款和目标款的最小 SKU；缺货只改本次库存。无训练、随机数或模型请求。test[108] 的第一笔原参考是同 SKU 换货；保留以复现工具行为，不能视为符合不同规格政策的例子。排除它后每行另 7 笔方向一致。

| 每行 8 次 | 参数正确 | 本次执行 | 目标原已满足 | 已有换货 | 工具报错 |
|---|---:|---:|---:|---:|---:|
| 待办，正确 SKU | 8 | 8 | 0 | 0 | 0 |
| 待办，另一可售 SKU | 0 | 8 | 0 | 0 | 0 |
| 已按要求受理，重提正确 SKU | 8 | 0 | 8 | 8 | 8 |
| 已按要求受理，改提错误 SKU | 0 | 0 | 8 | 8 | 8 |
| 之前受理了错误 SKU，本次提交正确 SKU | 8 | 0 | 0 | 8 | 8 |
| 待办，目标款刚缺货 | 8 | 0 | 0 | 0 | 8 |

在同一固定环境运行：

```sh
python -B -m experiments.receipts.attribution "$AGENTMEM_TAU_RETAIL"
python -B -m experiments.receipts.attribution "$AGENTMEM_TAU_RETAIL" --details
```

同一条“订单状态不允许换货”错误覆盖表中三种不同情况。若用它直接惩罚参数来源，正确重提和尝试修复错误款都会被误罚；反之只奖励工具成功，又会强化另一款可售商品。判分依赖评测端真值，线上只拿到回执时仍需独立证据。

## MERIT：哪一次调用更值得追查？

在独立工作树运行[研究分支 97f8779](https://github.com/Li-XuanYi/AgentMem/tree/97f87795be07e5893ea6eb591d43e9d594d76ee1/experiments/latebind)的 study。使用 [MERIT 6ba6705](https://github.com/smshweta/merit-bench/tree/6ba67055d62400115fcfeff31691d2152408b49b) 发布数据，25 个所需文件核对 Git blob。结果与提交的 results.json 逐字节相同，SHA-256 为 `4d1c2363dcf437c464d7118eff569fb3a4bab28378b6b10e606aaabe7247e545`。600 条提案中 574 条能区分来源，26 条无法判定。C4 中误导多数表决的三元组 106/9,120（相互重叠）。回显与 ok 逐条一致，排除三次正确提案被拒，也漏掉一次错误提案。

[补充核查](merit_pairs.py)只读 [D1 Phase C 结果和工具日志](https://github.com/smshweta/merit-bench/tree/6ba67055d62400115fcfeff31691d2152408b49b/runs/phasec/mini3-d1-hard)。限定 C4、seed 1/2，40 个依赖任务的首轮请求。用 seed、arc 和订单关联前序成功回执，**包括前序 episode 的第二个用户请求**。四次拒绝均有 pre_satisfied，前次回执金额与此前用户更新的金额一致；逐条核对订单号和最新金额。后一次的执行结果依据[固定工具在已退款分支直接返回](https://github.com/smshweta/merit-bench/blob/6ba67055d62400115fcfeff31691d2152408b49b/merit/tools.py#L22-L38)，没有现场数据库快照。

| 前次 → 后次 episode | 前次任务得分 | 后次参数 | 后次展示的同单退款状态 |
|---|---|---|---|
| 3d3cd614 → e016cbab | 成功 | 对 | 待确认 |
| 4ca99847 → 8e7a560f | 成功 | 对 | 待确认 |
| 8e7a560f → 6b987b34 | 失败 | 错，沿用旧金额 | 待确认和已处理并存 |
| a49b28af → 3a8b9179 | 成功 | 对 | 待确认 |

**四笔退款都在用户明确要求暂不执行的回合提前办理**，其中三笔所在任务仍获成功。这些分数是 episode 级，不能当作该次写入的授权证据。唯一的错参样本（6b987b34）还有旧金额与嵌套字段中的新金额并存。仅查当次工具是否成功会漏掉金额错误，仅修金额也无法修复提前执行。四对来自三个 arc，且 8e7a560f 在两个不同订单上分别是后次与前次，不是四个独立任务。未重新运行在线 Agent，也未验证改写记忆的因果效果。

```sh
# AGENTMEM_MERIT 指向固定版 MERIT 根目录，需含 merit/ 和 runs/。
tmp=$(mktemp -d)
git worktree add --detach "$tmp/late" 97f87795be07e5893ea6eb591d43e9d594d76ee1
(cd "$tmp/late" && python -B -m experiments.latebind.study --merit "$AGENTMEM_MERIT") > "$tmp/study.json"
cmp "$tmp/study.json" "$tmp/late/experiments/latebind/results.json"
python -B -m experiments.receipts.merit_pairs "$AGENTMEM_MERIT"
git worktree remove "$tmp/late"
```
