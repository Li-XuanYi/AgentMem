# 用未来访问核验当前决策

[研究报告与证明](../../docs/research/promises/) · [最初预案](PLAN.md) · [队列与派发检查](CHECKS.md) · [独立复测预案](REPLICATION.md)

按[原生 BabyAI 环境说明](../errands/README.md#环境)使用 Python 3.14、MiniGrid 3.0.0、Gymnasium 1.2.2、NumPy 2.4.2 和 pygame-ce 2.5.7。实际运行未设置 BABYAI_DONE_ACTIONS。保留断言。在仓库根目录依次执行。

```powershell
$env:PYTHONHASHSEED='0'
$env:PYGAME_HIDE_SUPPORT_PROMPT='1'
$env:SDL_VIDEODRIVER='dummy'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:AGENTMEM_WORKERS='8'
python -B -m experiments.promises.verify
python -B -m experiments.promises.run --dev
python -B -m experiments.promises.run
python -B -m experiments.promises.checks
python -B -m experiments.promises.replicate
python -B -m experiments.promises.score
python -B -m experiments.promises.failure
python -B -m experiments.promises.workspace
python -B -m unittest discover -s tests -p test_promises.py
```

临时批次在 .aris/promises45/。始终重新运行完整批次，避免混用本地缓存。开发只跑 128 个标准图种子，不参与正式统计。最后一条命令只需标准库，可检查已提交的逐任务结果、状态计数与抽象验证。全套仿真需可选依赖。

## 导航与对照

- [plans.py](plans.py) 的 optimal 在每个原序位置比较保留和跳过。平分按下标字典序最早。covers 是独立的两阶段切点算法。若剩余目标已空，两者都接受空计划。
- [simulation.py](simulation.py) 使用同一份已验证的 GoTo 进度逻辑，初始化时未消费观察。原专家 expert 与顺序进度 ledger 来自上一轮。promise 只派发最短充分子序列的首项，保留原任务进度。same 只在同一阶段内缩减，adjacent 只允许每个删除项被它在原剩余顺序中的直接后继包含。unsafe 把可以被任意后续目标包含的事项提前当作已完成。guard 使用相同建议，若首项目标不能保证推进原任务就改用 G1 首项，始终按实际观察更新真实进度。
- [run.py](run.py) 主样本所有任务单独运行 expert、ledger 和 promise。对其余预设对照，只有能在 ledger 路线逐步确认派发相同且未虚报进度时才允许复用。每 32 条强制重跑一条。[checks.py](checks.py) 另在每个种子上重跑整队列 G1 和单项派发 G1，核对初态、全动作序列与回报。再补充 guard。与 promise 的派发只在不可达进度有差别时可以复用。
- [replicate.py](replicate.py) 在独立种子上另外运行 G1。其余两种控制器在所有可能的可达进度上派发完全一致才允许复用前一控制器。每 32 个种子强制全部运行一次。score 校验两批初始指纹互不重合。[第一批](results/original.csv)与[复测](results/replication.csv)逐行列种子、结构、目标、动作数、回报、动作串是否偏离 I2、是否实际执行该组及进度开销。星号代表任意颜色。first_change 是 I2 首次改变当前派发相对待办首项的时刻，first_invalid_on_ledger 是沿 G1 路线首次发现宽松删项计划不充分的时刻，−1 代表未触发。均为已执行的动作数。

## 逻辑与存储

- [verify.py](verify.py) 穷举规范化任务，比较全轨迹搜索、切点覆盖和动态规划。[failure.py](failure.py) 是看过主结果后的反例核查。每个超时任务重跑 unsafe 和 I2。用两份进度机的联合状态搜索最短反例，再用阶段内全排列独立比对。输出里的目标编号从 0 开始，动作时刻从 1 开始。abstract_counterexample 的每个整数按位表示同一帧命中的目标。
- [compact.py](compact.py) 给每个可达非终局进度分配派发目标。枚举能同时代表多个进度的状态集合，其后继也须由某一集合完整包含。允许集合重叠。已终止分支不会再请求派发。块数从两两不兼容集合大小开始增加，找到第一个闭覆盖即停止。所有抽象任务的可行上界均与这个下界相等。
- [storage.py](storage.py) 使用 3 位描述原任务形状，每项 2 位类型、3 位颜色含通配。直接记录方案额外每项 1 位未完成标志。查表方案另计 3 位状态数、每行目标下标和每个观察类对应的后继编号，再加当前状态位。按任务向上取整到字节。初态编号 0。观察类按不同命中掩码排序，可由目标构造。用 tick 解包并逐转移核对。python_bytes 计序列化 bytes 对象及 Python 对象头。直接记录开销按相同长度的 bytes 计。两种账单均排除共享的专家栈、地图、导航状态、代码、临时求解工作区和离线复核轨迹。没有测量整个 Python 进程的峰值内存。
[workspace.py](workspace.py) 为事后诊断，只在单次 select 调用期间打开 tracemalloc。输出峰值会受 Python 版本及分配器状态影响。G1 采用相同的计划选择接口来计量，非原专家整个程序。
