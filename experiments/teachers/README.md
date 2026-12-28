# Published teacher replay

[Plan](PLAN.md) · [中文结果](../../docs/research/teachers/) · [Theory and evidence](../../paper/teacher-replay.md)

The programs use [the authors' trajectory archive](https://huggingface.co/datasets/avanturist/popgym-datasets-48-tasks/tree/ac02ef4f11cf3797689aeb760da271ea94f3df71) only. No checkpoint or unpickling is required. The archive is 246,568,731 bytes. Keep it outside the tracked files. The scripts validate its SHA-256 and read numeric NPZ arrays without extracting files to disk.

## Reproduce from the repository root

The reference environment uses Python 3.14. Use an isolated environment with assertions enabled. Visual reproduction also needs Matplotlib and a Chinese font such as Microsoft YaHei or Noto Sans CJK SC. Figure generation is optional. Only the downloads require network access. Running the evaluations writes the corresponding files in [results](results/).

~~~powershell
python -m pip install popgym==1.0.7 gymnasium==1.2.2 numpy==2.4.2 matplotlib==3.10.8
New-Item -ItemType Directory -Force .aris/s50 | Out-Null
curl.exe --fail --location --retry 3 "https://huggingface.co/datasets/avanturist/popgym-datasets-48-tasks/resolve/ac02ef4f11cf3797689aeb760da271ea94f3df71/POPGym.zip" -o .aris/s50/POPGym.zip
$env:SDL_VIDEODRIVER='dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT='1'
python -B -m experiments.teachers.count
python -B -m experiments.teachers.board
python -B -m experiments.teachers.floor
python -B -m experiments.teachers.nofeedback
python -B -m experiments.teachers.frame
python -B -m experiments.teachers.seven
python -B -m experiments.teachers.figure
python -B -m unittest discover -s tests -p test_teachers.py
~~~

The last command also works in a clean checkout with only Python's standard library. It recomputes paired contrasts and validates identities, integer score units, the memory inequalities, distance cases, hashes and the relationship between the two lower bounds and the conditional sample. It does not run the simulator or verify the original ZIP. The three original evaluations are **count**, **board**, **floor**. The reward input checks and radius-seven calculation are post hoc.

## Results and information flow

- [count.py](count.py) reads observation sequences and installs the two exogenous permutations via the environment's shuffler. The archived teacher actions are used only for the teacher. The controller tables and evaluator are from the [previous study](../recovery/). A file contains one episode. In [count.csv](results/count.csv), correct counts run from 0 through 51. The first error is one-based, with zero reserved for a perfect run. The normalized return is twice the correct fraction minus one. [count.json](results/count.json) contains full and unique-stream results. [nofeedback.py](nofeedback.py) compares the previously frozen eight-bit M2 machine with identical post-action destinations, updating before any reward.
- [board.py](board.py) samples a single compatible board per file and verifies every transition in the teacher log before the alternative policies are run. The exposed positions are evidence for the evaluator only. [board.csv](results/board.csv) uses integer ticks equal to 104 times undiscounted return. A teacher may flip an already permanent card. [board.json](results/board.json) reports return, completion and action count, with bootstrap intervals over files including their paired completion draws. [frame.py](frame.py) tests whether the two frozen policies can infer the same signal from the current public frame without an explicit reward.
- [floor.py](floor.py) and [seven.py](seven.py) read only the pre-action frames for the certificate and use the archived rewards to form the teacher contrast. The matched-pair lower bound excludes all unknown positions. No inference on the unobserved card values is required. The two output tables give lower bounds in the same ticks as the board comparison. The [proof](../../paper/teacher-replay.md) explains the scope and why a distance-eight extension would fail.

Archive aggregates are not paper test scores. These traces come from a demonstration dataset. No method here learned its policy from them. See [the original data collection code](https://github.com/CognitiveAISystems/RATE/blob/10afd9048e34abcff5899730f9e7d0a80ca7bdf2/src/additional/gen_popgym_data/gen_popgym_data.py) and [ELMUR Table 5](https://arxiv.org/pdf/2510.07151#page=21).
