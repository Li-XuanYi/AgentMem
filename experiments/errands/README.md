# BabyAI GoToSeq 记忆实验复现

[中文研究报告与图示](../../docs/research/errands/) · [预设比较](PLAN.md) · [追加复核](CHECKS.md) · [历史配对](PAIR.md)

## 环境

在仓库根目录用独立环境。实际运行使用 Windows、CPython 3.14.0、NumPy 2.4.2、Gymnasium 1.2.2、MiniGrid 3.0.0 与提供 pygame 导入的 pygame-ce 2.5.7。MiniGrid 的发布包声明依赖 pygame，故在装齐兼容接口后单独安装 MiniGrid。不要在同一环境装两个 pygame 实现。不要使用 Python 优化模式，保留断言。脚本不依赖主包安装。以下为 PowerShell 示例。

```powershell
python -m pip install numpy==2.4.2 gymnasium==1.2.2 pygame-ce==2.5.7
python -m pip install --no-deps minigrid==3.0.0
$env:PYTHONHASHSEED='0'
$env:PYGAME_HIDE_SUPPORT_PROMPT='1'
$env:SDL_VIDEODRIVER='dummy'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:AGENTMEM_WORKERS='8'
```

保持上游 BABYAI_DONE_ACTIONS 未设置。实际依赖放在仓库忽略的 .aris 内，用 PYTHONPATH 加载。代码和数据均来自本地固定版本，未改上游程序。[环境实现](https://github.com/Farama-Foundation/Minigrid/tree/v3.0.0) 和[环境文档](https://minigrid.farama.org/main/environments/babyai/GoToSeq/)可查任务语义。所有公开结果只含决策和指标，没有复制上游数据文件。

## 先复查两张地图

```powershell
python -B -m experiments.errands.fresh
```

[fresh.py](fresh.py) 不依赖搜索代码或本地缓存。它用逐条重新初始化的环境核对已提交文件里的 10 条最短成功序列以及 4 条在对应另一边未完成的短序列，另用上游坐标转换复核累计视野。只复核给出的路径，排除更短路径需以下完整穷举。

```powershell
python -B -m experiments.errands.screen 4
python -B -m experiments.errands.screen 5
python -B -m experiments.errands.meet
python -B -m experiments.errands.certify
python -B -m experiments.errands.control
```

[screen.py](screen.py) 用几何搜索筛选候选。这里只把转身和经过空地的路线用于找短例，不由此推断最优性。四步和五步筛选重复使用同一批种子。[meet.py](meet.py) 尝试在真实环境中走出两个相等的压缩状态，经过较远方向以拉长共同窗口。每个种子最多查 32 条候选。通过条件包括逐帧原生观测、所有格子的当前编码、朝向位置、携带物、步数、任务与已见位置集合。要求初始两次转向中只有一边面对 B，两侧都在交汇时才面对 A。

[certify.py](certify.py) 深度优先枚举，每找到一个更短解就缩短搜索上限。搜索结束时对每个不超过最短长度的层检查访问量，保证全部七种动作的每个排列都已实际执行。visited 中超过最短深度的项目可能只探索了一部分，不用于排除动作。[control.py](control.py) 在找到的两张地图上再走五个相同动作，重算阴性对照。符号 L、R、F、P、D、T、X 分别为左转、右转、前进、拿起、放下、切换、done。[冲突](results/pairs.json) 与[追加对照](results/control.json)均保存具体动作。控制器的环境索引用于离线找反例，不参与下面的策略评测。

## 重新运行两组原生任务

```powershell
python -B -m experiments.errands.run
python -B -m experiments.errands.score
python -B -m experiments.errands.verify
```

- [进度程序](progress.py) 只依赖 Python 标准库。程序阶段和目标类型颜色固定。每个观察后的压缩状态最多四位。[环境接口](world.py) 保留原控制器，不替换探索和避障。G1 只删除原始目标中的已完成项，不触碰临时导航项。第二套基于首个满足时刻的离线解释器逐步核验。每个任务分别核对地图、位姿、目标和时间限制。
- [run.py](run.py) 将本地八种子批次放在 .aris/grid43/paired。重启可用 `run --resume` 继续同代码版本的完整成功批次。重跑会更新本机实验结果。主比较两边都跑原生轨迹。某项消融在 G1 完整轨迹的每个观测后都产生相同的待办状态时，才复用该局。归纳可知在首次不同之前，确定性控制器的栈、动作与下一观察都相同。两套地图共 21,504 个策略与种子组合，主表实际执行 7,153 局、390,813 步。
- [score.py](score.py) 输出[逐局表](results/episodes.csv)和[配对汇总](results/summary.json)。[verify.py](verify.py) 将进度改成原栈加一个布尔量，重跑所有种子。同时用正前方真实格子独立核对图像解码，仅作断言。关闭复用复查 149 个种子、1,043 局，包括全部提前目击、有动作分歧和每 64 个种子的第一条。在每个提前目击时刻重跑单删和单留。[干预和等价复核](results/verification.json)中 blocks 连续同一位置只计一次，locations 统计不同物理位置。测试答案不进入控制器。
- [figure.py](figure.py) 可在单独安装了 Matplotlib 3.10 和中文字体的环境中运行，重建报告图示。地图局部取种子 466044 第 89 步的 x=7–9、y=18–20。

### 如何读逐局表

| 字段 | 说明 |
|---|---|
| expert、ledger、serial | 原专家、G1、只按当前顺序核销的程序 |
| early、late | 分别漏掉有后继组的提前完成、末组提前完成 |
| boundary、skip | 仅漏掉刚切换组时对非首项的提前核销、仅漏掉首组第一次提前目击 |
| stages | 依次执行的组及每组目标数，2+1 表示先完成并列的两项，再做一项 |
| eligible、first、last、writes | 有并列首组且有后继组，首次、末次提前目击的行动编号及次数 |
| close、both | 第一项完成的动作编号，该步是否也能完成第二项 |
| age、oldest | close 距末次和首次提前目击的行动数。both 为 1 时不纳入长间隔结果 |
| split、run | 相对 G1 首次行动分歧的编号，0 表示没有分歧。run 为 1 表示实际另跑 |

进度相关列全部取自同一种子的 G1 路径。所有结果按种子配对。核心 CI 用 `python -m unittest discover -s tests -p test_errands.py -v` 验证状态机、联合干预计数、汇总及穷举证据格式。没有安装 MiniGrid 的 CI 不能替代完整原生复现。
