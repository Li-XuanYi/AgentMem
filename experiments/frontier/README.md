# 24 位控制器的复现和计费

[中文研究报告](../../docs/research/frontier/) · [编码原理](../../docs/research/frontier/CODE.md) · [主预案](PLAN.md) · [空间敏感性](STRESS.md) · [增强对照](CONTROL.md)

在仓库根目录的隔离 Python 环境运行。原实验使用 Python 3.14。不要禁用断言。正式运行使用原始环境，日志只在测评端使用。三个 CSV 的一行是一局。每行的 ticks 除以 52 得原生回报，complete 为是否收齐，flips 为环境动作数。未设置训练阶段，不需要模型权重。

~~~powershell
python -m pip install popgym==1.0.7 gymnasium==1.2.2 numpy==2.4.2
python -B -m experiments.frontier.audit
python -B -m experiments.frontier.run
python -B -m experiments.frontier.stress
python -B -m experiments.frontier.control
python -B -m experiments.frontier.trace
python -B -m experiments.frontier.projection
python -B -m experiments.frontier.loss
python -B -m unittest discover -s tests -p 'test_commitment*.py' -v
~~~

| 入口及报告 | 独立排列 | 环境运行次数 | 动作数 |
|---|---:|---:|---:|
| [小局穷举](results/micro.json)，自建两种缩小牌组 | 37,170 | 223,020 | 3,909,576 |
| [主比较](results/native.json)及[逐局表](results/pairs.csv)，含两组等长度检查 | 2,048 | 14,336 | 1,348,178 |
| [分配压力测试](results/stress.json)及[逐局表](results/stress.csv)，含两组保留普通窗口的等长检查 | 2,048 | 16,384 | 1,534,598 |
| 回放主比较中成败不同的 53 局 | 0 | 106 | 10,600 |
| [增强对照](results/control.json)及[逐局表](results/control.csv) | 2,048 | 14,336 | 1,275,394 |
| [记忆替换](results/trace.json)重放增强对照及 77 个替换分支 | 0 | 4,173 | 370,974 |
| [统一解码与幸存串](results/projection.json) | 0 | 124 | 12,696 |
| [回放单条记忆首次丢失](results/loss.json) | 0 | 47 | 4,828 |

正式三个样本合计 6,144 个独立重置种子。各控制器的计分、回放和干预共 49,506 次原环境运行、4,557,268 次动作。表中以一套复现为准，程序调试、单测、核验复跑均不增加样本量。压力测试里的两种随机基线使用测评器提供的独立随机流，未按 24 位限制随机数发生器。小局只用于转移检查。两种等长控制器的编号或顺序可以不同，逐轮核对无序动作对。第一批同时缩短普通窗口，第二批保留共同普通上限，在读出配对距离后才统一截断。

[trace.py](trace.py)是看过结果后的诊断。先判断分歧是否都在次翻，发现有些发生在下一轮首翻，于是将切点统一为首次不同动作当时或之前最近的一次零回报。刚跨过位置 51 的探查还须根据首遍格式读入，再按回绕上限截断。修正这两个回放假设后，从头重放全部 2,048 个种子，核对两条原始轨迹的完成、回报和长度，且替换分支在原分歧步都采取受限策略的动作。替换包括读入的寄存器和对应解码方式，此后恢复原策略。定位依赖另一条完整轨迹，不能用于在线预测。

固定策略接口在 [policy.py](policy.py)。任意时刻只有三字节、公开画面和本步回报流向下一次调用。公开尺寸下的排列数和容量查表均与轨迹无关。测试文件位于 [test_commitment_frontier.py](../../tests/test_commitment_frontier.py)，包括组合边界、旧顺序反例、无效状态、三份逐局结果及主比较的独立二项检验核对。

[projection.py](projection.py) 对 76 个切点重新编码寄存器，直接用同一控制器读取。第 77 个切点是位置 51 的转折，仅写出状态发生变化。对其中 47 个立即改变动作的分支，逐项核对前后类别串与位置，保留真实动作的位置字段。[loss.py](loss.py) 在相关位置最后一次亮起并重新盖住后开始检查。在较长串中只有目标为最老且能直接缩短时才重写。其余情况记录首次遗漏与实际干预时间，不因难以单删而排除病例。初版诊断假定首次遗漏总能立刻单删，测试暴露待配和最老项仍在前面的情形，修正后在所有 47 局上重新执行。
