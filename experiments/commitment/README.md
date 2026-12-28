# POPGym 复现与计费

[中文研究报告](../../docs/research/commitment/) · [第一轮预案](PLAN.md) · [第二轮预案](FLEX_PLAN.md) · [精确上界](../../docs/research/commitment/BOUND.md) · [逐局证明](../../docs/research/commitment/CREDIT.md)

只运行 [POPGym 1.0.7](https://pypi.org/project/popgym/1.0.7/) 的 ConcentrationHard 原始环境。使用 Python 3.14、Gymnasium 1.2.2、NumPy 2.4.2。无需训练权重或外部服务。在仓库根目录的独立环境执行以下命令。原地重放会写入三份 JSON 报告。核对计算时保留 Python 断言。

~~~powershell
python -m pip install popgym==1.0.7 gymnasium==1.2.2 numpy==2.4.2
python -B -m experiments.commitment.exact
python -B -m experiments.commitment.forward
python -B -m experiments.commitment.native
python -B -m experiments.commitment.flex_run
python -B -m experiments.commitment.credit
python -B -m experiments.commitment.audit
python -B -m unittest discover -s tests -p 'test_commitment*.py' -v
~~~

- [exact.py](exact.py) 打印完整精确递推结果，与 [exact.json](results/exact.json) 核对。[forward.py](forward.py) 独立前向计数，核对其中三个精确分数。
- [native.py](native.py) 运行第一次环境研究，写入 [native.json](results/native.json)。[flex_run.py](flex_run.py) 用新的 1,024 个洗牌种子运行第二次，写入 [flex.json](results/flex.json)。[credit.py](credit.py) 事后用同一批种子复算首次访问顺序及单位节省，核对上一份报告后写入 [credit.json](results/credit.json)。
- 第一轮 10,752 局、954,960 个动作。第二轮常规 12,288 局、1,091,338 个动作。额外干预 1,725 局、147,060 个动作，其中 28,882 个动作是相同前缀重放。最后的数学核验再次重放 4,006 局、332,714 个动作，不扩大样本量。
- 每局起点相同，第二轮每个预算下的 immediate 逐字节和动作核对第一轮 implicit。5 字节时 extra 的轨迹也逐步相同。两个阶段的轨迹核验、汇总和统计在评测端完成。训练开销为零。

## 有限策略每步保留什么

[policy.py](policy.py) 和 [flex.py](flex.py) 的 act 函数每步读取公开观测、即时回报和一个固定宽度的 bytes。首次调用以 None 表示重置。返回动作、下一份 bytes 和诊断类别。类别只给统计器，下一步读不到。策略没有跨步的其他实例字段，不接收种子、步号、环境内部状态、上一步行动或正确标签。只在一次因果核查中，评估器给两个分支的其中一个传入强制首次兑现的开关，干预后的策略相同。

字内整数为 52×编号加地址，整体小端存储。每个地址可用编号数为 floor(256^B/52)。窗口按最近到达的未收走位置保存，已完成位置由公开观测跳过。先按长度再按字典序排列。普通编号覆盖互异串；额外的重复形状用两位置组合序号和删去后者的互异串编码。旧对退出编号另带后端点距扫描游标的距离。触发时下一动作已经发出，无需另藏一个待办队列。

| B 字节 | 每地址可用编号 | d=13 时互异上限 K | 可保留一对的长度 m | 互异串数 | 重复串数 | 退出编号数 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 322,638 | 5 | 4 | 173,486 | 10,777 | 54,912 |
| 4 | 82,595,524 | 8 | 6 | 61,949,486 | 2,498,977 | 6,795,360 |
| 5 | 21,144,454,380 | 13 | 8 | 16,926,797,486 | 270,606,817 | 415,134,720 |

逐个检查 1 至 13 的所有活动类别数。K 为当下字母表能完整编码的最长互异串。m 则必须同时满足全部字母表。更多类别结束后 K 在不超过 d 的条件下扩展。若仅剩一对，直接执行；若兑现使某类别不再出现，且游标仍为盖着的位置，则在第二次动作前按兑现后的字母表写入。

**计费边界。** B 是两次动作之间传递的全部可变任务状态。模式与位宽固定，方法没有跨任务学习参数、统计表或原文档案。按位宽、类别数及允许长度缓存的表格只含可从公式直接重算的整数，与牌序无关。公开观测每次含 52 个位置。临时搜索和计数使用当前观测、至多 13 类的数组及至多 13 项的串，最坏情况花费逐位置扫描和二次于串长的编号运算。Python 对象、解释器、临时数组、程序代码及用来做配对核查的外部记录不包含在 B 内。完整记忆参考策略使用位置列表及控制字段，不受这个位宽限制。该实验不能证明总进程内存或每个动作的计算成本占优。

## 指标

回报以环境逐动作奖励相加。报告内 ticks 是回报乘以 52 的整数。successes 为清空牌面局数，complete 为其比例，flips 是平均翻牌数。timeout 含最后一步恰好完成的局，unfinished 只计用尽步数仍未完成。revisits 是总翻牌数减不同地址数，含成功使用已知搭档。stuck 为从未访问的地址数。up 和 down 分别是回报严格上升和下降局数，repaired 和 harmed 单独计是否完成的反转。表内第一项策略为减数前的量。区间在洗牌层面配对重采样，未对多种预算或事后分析重复宣称显著性。

## 复核范围

首次另用 96 个种子复核 2,016 局，179,448 步。第二次额外用种子 880000 至 880127，从显式地址与公开匹配记录独立维护后缀。1,536 局、136,182 个动作逐步相同，包括 876 次扫描回绕、406 次旧对退出和 117 次三同类。[独立复核实现](audit.py)只在评价端运行。仓库另提供公开观测用例、最长地址退出测试、小字母表全部编号核对、官方环境额外种子检查和两种实现的一致性断言。实际轨迹核查未遍历所有 52 张牌的排列。
