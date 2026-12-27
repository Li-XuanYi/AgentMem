# 复现

在仓库根目录运行，要求 Python 3.11 或更高版本。只用标准库。单元测试默认运行小型证明核对和全部分层配置实验。没有安装 MemPatch 数据时跳过公开数据的重新评分。

```powershell
python -B -m experiments.dissent.audit
python -B -m experiments.dissent.layers
python -B -m unittest discover -s tests -p test_dissent.py -v
```

## 本地评测文件

来源为 [MemPatch-Bench: Auditing Post-Admission Memory Revision in LLM Agents](https://huggingface.co/datasets/Sylvan-Vale-Moon/MemPatch/tree/2648be8825e046a5243086594a62ce9f3927c9fb)，CC BY 4.0。使用 controlled 的 calibration、synthetic、hard 与 source_backed 的 real_world。仅在本地读取。仓库只分发派生统计，没有发布任务原文。下例把文件下载到已被忽略的目录。请使用新的输出目录或先前同版本、同程序的目录。脚本拒绝覆盖不同的预测。

```powershell
$base = 'https://huggingface.co/datasets/Sylvan-Vale-Moon/MemPatch/resolve/2648be8825e046a5243086594a62ce9f3927c9fb'
$root = '.aris/mempatch-2648be8'
New-Item -ItemType Directory -Force -Path "$root/data","$root/labels" | Out-Null
curl.exe -fLsS --retry 3 "$base/SHA256SUMS.txt" -o "$root/SHA256SUMS.txt"
foreach ($split in 'calibration','synthetic','hard','real_world') {
    curl.exe -fLsS --retry 3 "$base/data/$split.jsonl" -o "$root/data/$split.jsonl"
    curl.exe -fLsS --retry 3 "$base/labels/$split.labels.jsonl" -o "$root/labels/$split.labels.jsonl"
}
$env:AGENTMEM_PATCH = (Resolve-Path $root).Path
$out = '.aris/dissent-reproduction'
python -B -m experiments.dissent.study --data $root --out $out --mode predict
python -B -m experiments.dissent.study --data $root --out $out --mode score
python -B -m experiments.dissent.transfer --data $root --out $out
python -B -m experiments.dissent.revision --data $root --out $out
python -B -m experiments.dissent.size --data $root --out $out
python -B -m experiments.dissent.limits --data $root --out $out
python -B -m unittest discover -s tests -p test_dissent_limits.py -v
python -B -m unittest discover -s tests -p test_dissent.py -v
```

读取数据时核对公开文件清单。第一步先固定 500 个随机操作，才对校准组计算单个已选操作的成败。模型从不接收正确操作列。随后保存其他三组的全部预测，第二步打开相应评分文件。首次预测文件的 SHA-256 为 `1cfb051685d09596f02a2848c57d41f05b24d8f21da69ccdb5fff2fa6de6b422`。其余三项为查看初次得分后的分析。公开来源集每个项目的归属只用于分折。不要把重复计算的同一次得分当作新任务。
