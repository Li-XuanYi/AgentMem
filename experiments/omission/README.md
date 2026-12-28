# 从有意省略中学习记忆

[研究结论](../../docs/research/omission/) · [预案](PLAN.md) · [冻结后复核](AUDIT.md)

沿用[上一轮环境](../errands/README.md#环境)，在项目根目录进入安装好 MiniGrid 3.0.0、Gymnasium 1.2.2、NumPy 2.4.2 和 pygame-ce 2.5.7 的 Python 3.14 环境。保持默认动作语义，不设 BABYAI_DONE_ACTIONS。不可用 -O。

```powershell
$env:PYTHONHASHSEED='0'
$env:PYGAME_HIDE_SUPPORT_PROMPT='1'
$env:SDL_VIDEODRIVER='dummy'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:AGENTMEM_WORKERS='8'
python -B -m experiments.omission.data
python -B -m experiments.omission.fit
python -B -m experiments.omission.evaluate
python -B -m experiments.omission.score
python -B -m experiments.omission.contrast
python -B -m unittest discover -s tests -p test_omission.py
```

前四条依次采集训练数据、选择并冻结程序、独立测试、汇总结果。第五条是事后重放，独立运行单目标的四个并列程序并核查晚补做反例。开发检查对前三条加 --dev，按顺序先完成正式拟合再做测试开发检查。重新评估时先跑完整 evaluate 再汇总，避免混用旧批次。中间文件保存在 .aris/omit44/。无需仿真依赖也能对公开文件运行最后一条单元测试。

- [rules.py](rules.py) 的 step 只更新一个程序。update 用整数的不同位并行执行所有候选，仅在训练和离线计分时使用。一个程序编号为 (((7i+j)×4+m)×16+f)。m 的低位约束类型，高位约束颜色。颜色未指定时视为任意。f 从最低位到最高位分别定义 (0,0)、(0,1)、(1,0)、(1,1) 的输出。
- [world.py](world.py) 只在原专家首次开始处理 B 时插入一次决定。训练探查把这一步固定为移除 B。早于这个时刻的物理动作与原版相同，晚于它的规划和动作可以完全不同。训练到计划耗尽时不再空等，记录未成功。大图评估始终保留原时限。测试时四个实际运行分支包括原版、所选程序、手编 OR 和无条件跳过，后两者仅对适用任务运行。各次重置检查初始状态一致。对手编位和程序逐个核对完整动作序列。
- [data.py](data.py) 将评估用的 B 命中记录和程序输出分列。所有裁判进度只用于离线断言，学习损失没有这些输入。冻结文件中的 spent 计入整批采样溢出，三个池共享指令筛选，screen 不能相加。各分支执行前另有一次重置。模型 steps 是实际选用的轨迹步数。低成本对照指动作预算上限相同，各任务长度不同，末尾不足一条完整轨迹时停止。
- [fit.json](results/fit.json) 给出损失、候选列表和 8 组小样本拟合。direct 的损失等于负的累计原生回报增量乘以一百万。其他损失按错误轨迹数计。single 把成功前所有前缀和成功时刻都用于约束，固定 OR 时可用作带记忆先验的强对照。
- [paired.csv](results/paired.csv) 每任务一行。cut 是已执行的动作数。called 为 0 表示到结束也无需读位。hits 按一基序号记录前缀内命中，suffix_hits 只计计划耗尽或终止前的后继步骤。空字段对应不适用任务。[summary.json](results/summary.json) 记录分层和并列解的测试范围，任何分析都不用于重新选程序。
