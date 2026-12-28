# Restored histories in BabyAI

[研究报告](../../docs/research/loops/) · [候选与范围](../../docs/research/loops/CANDIDATES.md) · [训练前方案](PLAN.md) · [冻结模型](results/train_model.json)

沿用[原生环境安装](../errands/README.md#环境)。使用 Python 3.14、MiniGrid 3.0.0、Gymnasium 1.2.2、NumPy 2.4.2、pygame-ce 2.5.7，不设置 BABYAI_DONE_ACTIONS，不使用 -O。下列命令从仓库根目录运行，按顺序覆盖可再生结果。只有最后两张图需要 Matplotlib 3.10 与中文字体。

```powershell
$env:PYTHONHASHSEED='0'
$env:SDL_VIDEODRIVER='dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:AGENTMEM_WORKERS='6'
python -B -m experiments.loops.collect train
python -B -m experiments.loops.collect boss
python -B -m experiments.loops.collect visit
python -B -m experiments.loops.ablation
python -B -m experiments.loops.audit train
python -B -m experiments.loops.audit boss
python -B -m experiments.loops.audit visit
python -B -m experiments.loops.diagnostics
python -B -m experiments.loops.optimal
python -B -m experiments.loops.deadline
python -B -m experiments.loops.bounds
python -B -m experiments.loops.figure
python -B -m experiments.loops.delay_figure
python -B -m unittest discover -s tests -p 'test_loops*.py'
```

## 重放与诊断

- [world.py](world.py) 的 `run` 只拦截原始 B 栈块的第一次派发。空计划的干预臂每步提交 done，仍调用真实环境直到终止。正式决策只读 `receipt`。筛选评估与训练记录中的 `mask` 是四个候选位的组合，`truth` 在决策后由评估器读取。`*_native.csv` 的首次和末次间隔均按手编事件定义，只有 K1 对应动词采用相同规则时才是它的触发间隔。
- [probe.py](probe.py) 中的 `clean` 包含四臂匹配和后缀动作前缀核对。[ablation.py](ablation.py) 将两臂实验独立重跑，冻结后才与四臂存档核对。重新使用同一份候选条件表，不读取其他臂成功标签。计费中的交互步数不含纯重置，所有收集任务数与筛选范围见预案。
- [audit.py](audit.py) 只复查实际出现的正向翻转，重新运行四臂并按记录动作在新实例执行。每对额外耗费一次筛选专家与两次四臂。严格要求真操作在插入两步内首次记 B，四边在交接前同一时刻记 A，排除阶段完成时同步给下一项记功、空操作侧跳过后偶然补做等情况。独立复算时没有用这些内部标志选择部署动作。
- [optimal.py](optimal.py) 在训练案例中离线克隆自己的模拟器，逐层搜索七种动作，保留并列最短路径。物理身份、朝向、物体位置、门状态、指令缓存、手持、各级进度与上次手持状态均进入合并键。相同状态仅保留最早抵达时刻，剩余时限更多且成功奖励更高。最长首动作不相交案例另关闭距离剪枝复核。训练最优性检查的 59,858 次交互在 [train_optimal.json](results/train_optimal.json) 分列。
- [deadline.py](deadline.py) 取两个留出分布最长的严格匹配，各自的末段目标是固定的门，尚欠的 B 为可移动红球或绿盒。首次移动前必须先面向它。放宽成穿过所有非墙物体的导航，按是否还需面向 B、位置和朝向反向算距离，只排除连放宽距离都无法在已知上界内达到的状态。两次搜索只用于选取共同后缀。最长匹配的独立下界见 [bounds.py](bounds.py)，从两条动作串出发，不依赖搜索全局状态键的正确性。动作 0–6 按顺序为左、右、前、拿、放、开关、等待。可只运行 bounds 快速核验 174 步案例。
- [diagnostics.py](diagnostics.py) 计算对称位错误下相对始终保留的临界概率，不模拟额外方法。正式对照和额外诊断分表。四臂中的插入轨迹不属于自然部署测量。
