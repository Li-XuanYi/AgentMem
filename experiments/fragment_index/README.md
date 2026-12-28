# 固定字节的会话检索

这里检验两个地址写入器 W1 和 W3。每条记录含三个 384 维 int8 方向和 384 字节词表，合计 1,536 字节。各策略另用 512 字节的全局头。读器在取回前五条之前不能重读原文。分数定义、试验范围和数据限制见[试验约定](PLAN.md)与[评审记录](../../docs/research/fragment-index/REVIEWS.md)。

## 数据

在 AgentMem 仓库根目录运行。原始文件、问题、预测、语料文档及模型缓存保留在忽略目录 `.aris`。本目录不分发这些文件。代码校验输入。分别按原始数据许可使用。

| 文件 | 路径与说明 |
|---|---|
| [LoCoMo 10 个对话](https://github.com/snap-research/locomo/blob/main/data/locomo10.json) | `.aris/lme-prep/locomo10.json`，SHA-256 见 [data.py](data.py) |
| [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) | `.aris/longmemeval/longmemeval_s_cleaned.json`，SHA-256 见 [data.py](data.py) |
| [作者评分器](https://github.com/xiaowu0162/LongMemEval/blob/main/src/retrieval/eval_utils.py) | `.aris/lme-prep/longmem_eval.py`，摘要见 [score.py](score.py)。复用原研究对 NumPy 2 中 asfarray 的兼容处理 |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | 放入 Hugging Face 本地缓存。整段 MiniLM 分数由[先前程序](../decision_memory/dense/minilm.py)生成，沿用[上轮缓存及哈希](../decision_memory/retrieval/README.md) |
| [BEAM 100K](https://huggingface.co/datasets/Mohammadta/BEAM/tree/3205395e897e7318c7b094ef4e6047b9b82dbb03/data) | 附加诊断使用 `.aris/fragment37/beam.parquet`。见[数据结构与映射](BEAM.md) |

## 环境和运行顺序

编码环境使用 Python 3.10.20、PyTorch 2.10.0+cpu、transformers 4.42.4、pyarrow 23.0.1、NumPy 1.26.4。排序与统计使用 Python 3.14、NumPy 2.4.2、scikit-learn 1.8.0、SciPy 1.17.1、rank-bm25 0.2.2。两个环境应使用同一工作目录。命令使用 PowerShell 环境变量。每个阶段按下列顺序只跑一次，在独立工作副本复核以免覆盖已有记录。缓存会按无监督的编码输入文本去重，查询在部署时独立提供。排序阶段不使用问题在语料里出现的次数。

先在编码环境执行下列命令。若缺原整段缓存，另按上表生成。

~~~powershell
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
$env:OMP_NUM_THREADS='7'
python -B -m experiments.fragment_index.data
~~~

再在统计环境依次运行。fit 只用 LoCoMo 进行十折留一对话和全部训练。build 在输入问题前生成每个写入器单独的二进制文件。predict 只需固定的查询向量及词项、会话数量与索引记录。compare 添加原文和不设限的基线，最终 score 才调用作者评分程序。diagnose 读取标签，独立计算[切点可达性上界](LIMITS.md)，不参与写入或评分。

~~~powershell
$env:PYTHONHASHSEED='0'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m experiments.fragment_index.run fit
python -B -m experiments.fragment_index.run build
python -B -m experiments.fragment_index.run predict
python -B -m experiments.fragment_index.run compare
python -B -m experiments.fragment_index.run score
python -B -m experiments.fragment_index.diagnose
python -B -m unittest discover -s tests -p "test_fragment*.py" -v
~~~

BEAM 采用已经冻结的 LoCoMo 参数。prepare 和 score 在编码环境执行，predict 使用上述统计环境。先读取所有问题文本与原始消息，再读同一个文件中的引用标注。最后按对话聚类，样本只有二十个对话。其消息级证据指标属于本研究的附加诊断。

~~~powershell
python -B -m experiments.fragment_index.beam prepare
python -B -m experiments.fragment_index.beam predict
python -B -m experiments.fragment_index.beam score
~~~

## 读写边界

- [W1](PROBE.md)在当前会话中为每个片段生成两道检验，选择两个方向。额外编码视图会增加写入成本。[W3](CREDIT.md)训练时改变一个会话的切分，计算对其他证据能否同时进入前五的影响，推理只用当前会话。它不需要两个额外视图。
- [banks.py](banks.py)为每个方法分别落盘。原文库按用户轮用一个空格连接的 UTF-8 字节计量。若将全部记录按源顺序写入一个连续库，另需每条一个 64 位起点及最后一个终点。文件与数据库的管理开销、解释器、外部编码器和训练历史不在这个逻辑字节数里。临时计算允许在写入期间查看当前会话。各压缩方法共用固定结构，返回五条的字节数不保证相等。
- 训练阶段的临时替换不是自然发生的试错。每条回执是已标注训练问题在一次计算干预下的排序变化。初始建库均不见查询、证据或未来内容。批量实验为多个对照复用编码，从本地磁盘重读已编码的数值来模拟输入。整个离线进程并非只分配了单个方法部署所需的内存。
- `fit.seal.json`、`build.seal.json`、`bounded.seal.json`、`predict.seal.json` 用于在阶段之间核对输入、脚本和输出。记录可核查本次执行的内容一致性，不能据此证明外部预注册或数据保密性。若更换运行路径或依赖，请在新工作目录从头复核。

## 评分后的诊断与结果

在统计环境继续执行下列命令。读预算诊断校验的是本次运行的预测和汇总文件摘要。排序环境或序列化不同导致校验失败时，应先比对所有排名及主指标，不应直接替换摘要。BEAM 的补充检查用 `--reference-python` 指向可读取 pyarrow 的解释器，若两环境合一可省略此参数。

~~~powershell
python -B -m experiments.fragment_index.compact build
python -B -m experiments.fragment_index.compact check
python -B -m experiments.fragment_index.compact audit
python -B -m experiments.fragment_index.read_caps
python -B -m experiments.fragment_index.budget_bound
python -B -m experiments.fragment_index.delivery
python -B -m experiments.fragment_index.beam_limits --reference-python "$HOME/miniconda3/envs/llm-project/python.exe"
python -B -m experiments.fragment_index.export
~~~

[精简索引](COMPACT.md)分别检查记录内容、独立读取、事后对照及切分类的检验下界。[字节限制](READ_CAPS.md)使用原排名。[切分可达性](BUDGET_BOUND.md)、[原文片段长度](DELIVERY.md)及 [BEAM 诊断](BEAM_LIMITS.md)可访问证据标签，只用于解释失败。最后一步核对阶段记录并导出[聚合数据](results/)。[研究结论](../../docs/research/fragment-index/)区分预定比较和事后分析。其余校验摘要记录本次执行的文件内容，路径和计时会影响摘要，不要求跨机器逐位相同。
