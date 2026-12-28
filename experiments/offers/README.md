# ConvLab-2 的跨轮记忆实验

[结论、失败案例与信用分析](../../docs/research/offers/) · [A/B 预案](PLAN.md) · [R1/R2 预案](BINDING.md) · [原始代码清单](upstream.json)

## 如何运行

从项目根目录启动。实际运行使用 Windows、Python 3.10.20、NumPy 1.26.4、CPU 版 Torch 2.10.0、matplotlib 3.10.8 和 fuzzywuzzy 0.18.0 的纯 Python 匹配。为老版模拟器单独建环境，不在此环境安装主包。以下 PowerShell 示例中的 python 指向该隔离环境。检查下载源和[上游使用条款](https://github.com/thu-coai/ConvLab-2/blob/b014b81fcb1ff74f54681917eee39c14c87af3e5/LICENSE)后再运行，目标模型由上游从 pickle 加载。脚本对清单中的所有文件做 SHA-256 校验，已存在但不同的版本会报错。保持 Python 断言启用。

```powershell
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 matplotlib==3.10.8 fuzzywuzzy==0.18.0
$env:PYTHONHASHSEED='0'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m experiments.offers.prepare
python -B -m experiments.offers.verify
python -B -m experiments.offers.run
python -B -m experiments.offers.score
python -B -m experiments.offers.bind_run train
python -B -m experiments.offers.bind_run test
python -B -m experiments.offers.replay
python -B -m experiments.offers.reentry
```

- [prepare.py](prepare.py) 将固定版本的子集放到本地 `.aris/conv42`。六个独立进程在 `.aris/offers42` 运行，模拟器日志和逐批中间文件只留在本机。不要同时运行同一试验的两个实例。重新运行会更新对应结果文件。不同平台或库版本的随机路径可能不同。
- [verify.py](verify.py) 用种子 0 到 99 将原版两方、评测器和逐轮记录与带计数器的系统比较。[session.py](session.py) 负责闭环执行，[identity.py](identity.py) 控制推荐实体，[score.py](score.py) 生成 [逐局表](results/episodes.csv) 和[第一批统计](results/summary.json)。每局的最后一次调用包括结束动作，随后助手生成的未送出答复不计入推荐或读取。lookups 是助手策略中数据库查询的调用次数，含结束调用，不含评测器查询。
- [reference.py](reference.py) 只用当前动作和更新前的状态取得候选。[binding.py](binding.py) 仅传递修改过的输入副本给 RuleDST。用户、评测器和策略接收的原始动作不变。轨迹、上次写入时间和目标摘要仅供评测。[fit.py](fit.py) 只看训练样本，固定平局和置乱规则。训练选择保存在 [fit.json](results/fit.json)。
- [bind_run.py](bind_run.py) 绑定运行编号、源码摘要、上游版本、策略和逐批校验值。test 重新核对已有训练结果。已有两批缓存时可用 `bind_run report` 重算[第二批统计](results/binding.json)和[逐局表](results/binding.csv)。更换采样代码需重跑训练和测试。表内 seen 表示该初始目标连同域顺序在训练中出现过，gaps 是各次替换时距离最近一次同值源写入的轮数。空项表示没有触发，book、recall 为空表示无定义。
- [replay.py](replay.py) 关闭轨迹共享，打乱种子和策略顺序，用原版用户、策略与没有记录功能的最小状态跟踪器验证四个实际策略。[复核统计](results/replay.json) 另外包含所有触发训练词的独立重算及抽样逐轮核对。[reentry.py](reentry.py) 从训练种子重新运行单次修改分支，检查[何时复触](results/reentry.json)。两项均为核验，算法不可见核验结果。
- 更改回放缓存格式后完整重跑，冻结的训练规则和第二批逐局表、汇总逐字节不变。预案与匿名材料沿用评审时的表述。纠正一处计数，Agenda 源码有四种含 same 的分支，第二批原版实测出现三类，见[研究说明](../../docs/research/offers/)。

主包在 Python 3.11 及以上可离线复算成败配对、校验缓存拒绝条件和输入边界。CI 中这组检查不下载上游，也不冒充重新运行模拟器。

```powershell
python -m unittest discover -s tests -p test_offers.py -v
```
