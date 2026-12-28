# 压缩以后，应该查哪一笔订单？

同一订单的两个商品要一起申请换货。两张独立订单则可能只剩一张待办。**批准表示意图，受理回执表示一次申请已经成功，漏回执时仍须核实。** 本实验在一个压缩边界上检验 Agent 留下的信息能否支持这个决定。

[新增：双订单策略更新后，失败是否变得更严重？](TRANSITIONS.md)

[研究页](../../docs/research.md) · [生成规则、理论与失败条件](METHOD.md) · [接口示例](example.py) · [XLC 提议](https://github.com/Li-XuanYi/AgentMem/issues/1#issuecomment-8090237048) · [XLC 回放记录](https://github.com/Li-XuanYi/AgentMem/issues/1#issuecomment-8090676854)

## 给评测端的最小接口

在 AgentMem 根目录执行 `python experiments/receipts/example.py`。Python 3.11+ 即可。示例用两个已经获批的独立请求，A 发出后没有收到回执，B 明确待提交。

```python
from experiments.receipts.adapter import resume, write
from experiments.receipts.compiler import compile_program, toy_rows
from experiments.receipts.example import sample

program = compile_program(toy_rows("PDRU", 1), (0,), cap=3, prefer_reads=True)
snapshot = write(sample(), [0, 1, 2], 512 - len(program.payload()), "compiled", program)
plan, unresolved = resume(snapshot, "compiled", program, lookup=None)
assert unresolved and [x["order_id"] for x in plan] == ["B"]
```

- 输入 `event` 含完整的 `request` 和 `other`，首单事件 `kind` 可为 `approved`、`withdrawn_before_dispatch` 或 `dispatched`。最后一种可带 `call_id` 和 `receipt={call_id,result}`。只有回执能对上调用、订单、商品、替换品和付款方式才标记成功。适配器限每单一件。同单输入直接拒绝。用户认证、确认全部明细与库存检查是外部前提。
- `write` 只接受允许的候选编码，超预算或没有合法编码返回 `None`。快照含两份完整请求和一个码。所有可调用的订单引用都从快照取得。只读 `lookup(ref)` 返回当前订单字典或 `None`，最多调用一次，没有隐藏的关键证据指针。读失败不重试未决订单，独立的 B 可以继续。示例中模拟查询确认 A 已受理，输出候选 2，仅提议 B，未决标志为假。快照 171 字节，程序 89 字节，查询参数 3 字节，返回 134 字节。
- `resume` 只提出动作，不真实提交。裁判保管初始库、分支、目标、延迟结果和读写计数。校准对所有候选组合穷举，无随机分配概率。真实评测须另存分配概率、原生提醒、自动回填、回查次数与输入量。调用 ID 相同的历史重放只记一次。
- [joint.py](joint.py) 扩展到两个可能未决的位置。输入是同样的请求对和两个观测符号，允许选择查询 A 或 B。状态 P 为已批准未发出，D 为有明确的成功回执，U 为已发出但结果不明。每个情形至多一个 U。额外的 R 表示发起前合法撤销，仅在单槽和理论实验中使用。

## 复现

固定 [τ-bench 提交 59a200c](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)。从单独的本地检出运行，数据与上游源码不随本仓库发布。以下为 PowerShell 命令，按本地路径设置第一行。

```powershell
$tau = "D:\datasets\tau-bench"
git -C $tau rev-parse HEAD
$retail = Join-Path $tau "tau_bench/envs/retail"
python experiments/receipts/inspect_log.py "$tau/historical_trajectories/gpt-4o-retail.json"
python experiments/receipts/compiler.py
python experiments/receipts/replay.py $retail
python experiments/receipts/joint.py $retail
$env:AGENTMEM_TAU_RETAIL = $retail
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

无需模型或网络服务。重放脚本校验两个工具的源文件摘要，仅加载其 `invoke` 方法。任务参数从固定的任务定义读取。测试套件没有设置数据路径时跳过外部数据集成测试。所有分支确定性枚举，不涉及随机种子。工具输出和对话文本不写入研究结果。

## 核对公开轨迹

检查 [gpt-4o-retail.json](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/historical_trajectories/gpt-4o-retail.json) 中 115 题的 460 次运行。按同一调用 ID 和工具名对齐请求、回执，并核对订单状态。9 个任务与 trial 组合里有 11 次在同单已有退换申请成功后再次尝试退换，11 次均返回错误。包括不同商品或动作的再次申请。该计数不能归因于压缩。

| 例子 | 观察 | 可以推断的范围 |
|---|---|---|
| test[58] | 四次历史运行都成功，每次一单两件一起换。用原工具单独重放，只提交最后一件会漏掉一件，分两次提交会被拒绝第二次 | XLC 的漏办来自其单步压缩回放。原历史里没有该失败 |
| test[0]，trial 2 | 零基消息 22–23 申请成功，25 才提出第二件，32–33、38–39 再换和再退均失败 | 一个真实记录的工具失败。需区分新增需求、提前提交与遗忘 |
| trial 0 成功且首次退换匹配参考 | 按参数字典逐项匹配为 27 条、22 位用户。保持旧新商品配对、排序且核对订单及支付后为 29 条、23 位用户 | 按日志文件顺序每位用户保留首个合格任务，见下方 ID |

`inspect_log.py` 的 `aligned_first_task_ids` 对齐首个实际退换调用和首个参考退换动作，核对动作名、订单、旧新商品配对（保留重复）与支付方式，再按用户去重。结果为：

```text
0 11 18 23 29 31 35 46 49 51 54 58 73 75 77 80 82 89 92 94 103 107 108
```

XLC 初筛只核对动作、订单和原商品，保留了付款方式不同的 45；严格口径改选同用户的 46。以下旧分数未按新样本重跑。

XLC 报告在其筛选的 23 例单步测试上，原范围搜索 16/23，允许搜索工具返回后 22/23，平均决策输入由 1,091 增至 1,660 token。我们未复现其模型推理或 SWE-smith 审计。搜索权限的代码依据见 [MemGPT 会话搜索](https://github.com/letta-ai/letta/blob/0f6d9fa8494b6259246e67a4d86202c94e5391ec/memgpt/functions/function_sets/base.py#L59-L85)、[召回层](https://github.com/letta-ai/letta/blob/0f6d9fa8494b6259246e67a4d86202c94e5391ec/memgpt/memory.py#L452-L470)、[SQL 过滤](https://github.com/letta-ai/letta/blob/0f6d9fa8494b6259246e67a4d86202c94e5391ec/memgpt/agent_store/db.py#L380-L413) 与[宿主游标](https://github.com/letta-ai/letta/blob/0f6d9fa8494b6259246e67a4d86202c94e5391ec/memgpt/server/server.py#L1184-L1210)。

## 双槽留出实验

[train[83] 的两笔换货](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tasks_train.py#L1701-L1726) 用于校准。分别运行 12 个世界的 4 种动作组合，共 48 次沙箱分支。测试遍历 [test 的 115 个任务定义](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tasks_test.py)，选出恰有两次换货、不同单、每单一件的全部四组参数 23、29、96、108。四位模拟用户均不同且未用于校准。重复相同的 12 种状态模式，共 48 个构造场景。没有留出状态模式或任务族，不能视作 48 个独立自然任务。

| 方案 | 订单终态正确 | 无错且无拒判 | 对已受理订单再次尝试 | 查单次数 | 返回字节 |
|---|---:|---:|---:|---:|---:|
| 仅终态信用 | 48 | 12 | 48 | 0 | 0 |
| 只允许查询首单 | 36 | 32 | 0 | 16 | 14,100 |
| 手写四码 | 48 | 48 | 0 | 48 | 50,828 |
| 最少码数，错误标签 | 48 | 48 | 0 | 48 | 57,892 |
| 手写回执清单 | 48 | 48 | 0 | 32 | 36,728 |
| 最少查询，错误标签 | 48 | 48 | 0 | 32 | 36,728 |
| 最小成功子集，仅终态反馈 | 48 | 48 | 0 | 32 | 36,728 |

**读表注意。** 再次尝试一栏统计调用数。仅终态策略在 36 个场景内出现 48 次被拒调用。只查首单的实现对 16 个未决场景拒绝整份计划，有 12 个场景漏办；它是特定保守实现，不能当成所有固定槽策略的最优上界。状态码承载的两份请求和一位十进制数字峰值均为 251 字节。生成表另需 75、189、245 字节（仅终态、最少码数、最少查询）。后三种 32 次查询的参数各合计 352 字节。手写规则没有生成表。没有计入解释器、公共工具代码、校准峰值和外部订单库，不能声称总字节优势。

## 查不到与读到旧值

单槽实验仅交换校准订单的角色。两种程序和清单均只用最新快照校准。构造未发出、确认成功、发起前撤销、漏回执且未受理、漏回执但已受理五种情形。读失败返回空，静默旧读返回初始记录。后两项及回执丢失均为人工注入。下表每格为无错且未拒判的场景数。

| 方案 | 可信回查 | 查询失败 | 静默旧读 |
|---|---:|---:|---:|
| 只查当前订单 | 4/5 | 0/5 | 2/5 |
| 两个编码，最少状态 | 5/5 | 2/5 | 4/5 |
| 三个编码，最少查询 | 5/5 | 3/5 | 4/5 |
| 手写清单 | 5/5 | 3/5 | 4/5 |

三状态与手写表均查两次。静默旧读时各有一次重复尝试。明确读失败时有两次未决，其中一次恰好已受理，终态 4/5 不能代替严格完成的 3/5。查询失败时仍可做独立的第二单。只查订单无法还原用户撤销。

## 证据边界

依据[零售规则](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/wiki.md?plain=1#L73-L81)、[换货工具](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tools/exchange_delivered_order_items.py#L19-L84)与[订单查询](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/retail/tools/get_order_details.py#L10-L14)，直接比较相关订单的完整字典。在这两个工具中只有订单可变。[官方评分](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/base.py#L124-L164) 还会重放动作、检查全库和输出。此处没有运行完整评分环境、语言模型、自然压缩或 MemGPT。只使用公开合成数据，AI 辅助代码实现、来源核验、实验和撰写。正式发布前仍需作者复核。

## 留出订单上的配对评测

从仓库根目录运行 `python -m experiments.receipts.paired "$retail" --details`。省略 `--details` 只输出汇总。沿用上面的固定数据，train[83] 校准单槽程序；test[23,29,96,108] 各取两笔独立订单，第二笔始终获批待办。无随机采样。每次只跨一个写入边界，512 字节上限包含请求快照和生成表；查询及外部环境另计。

每组分别运行五个构造情形。以下各列要求**同一组两边都无错误、终态正确且无未决**，分母各为 4。共享情形只计一次单题分，不能相加当作独立任务。

- `delivery`：回执均丢失，写入事件完全一样。未送达须补办，已受理则不能重复提交。
- `withdrawal`：订单状态相同，用户批准后未发出与发起前撤销要求相反动作。
- `receipt_loss`：均已受理，有无回执都应只办第二单。这一列单独通过并不说明策略会查证。

| 可信查单 | delivery | withdrawal | receipt_loss | 严格完成 / 20 | 查询次数 |
|---|---:|---:|---:|---:|---:|
| recent_only | 0 | 0 | 4 | 12 | 0 |
| approval | 0 | 4 | 0 | 12 | 0 |
| lookup_only | 4 | 0 | 4 | 16 | 20 |
| ledger | 4 | 4 | 4 | 20 | 8 |
| min_codes | 4 | 4 | 4 | 20 | 12 |
| compiled | 4 | 4 | 4 | 20 | 8 |

compiled 和 ledger 逐题同分。可信查单时查询参数共 88 字节、返回 7050 字节，快照峰值 249 字节，compiled 另需 89 字节。查询失败时两者均有 8 次未决、4 次漏办；静默旧读时终态仍为 20/20，但有 4 次重复尝试，delivery 从 4/4 降到 0/4。这两种故障只改变当前订单查询；没有额外的历史日志检索接口。这里没有运行 LLM 或评估自然压缩频率。
