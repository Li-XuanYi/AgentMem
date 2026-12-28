"""用最小闭覆盖编译允许提前终止的确定派发机。"""

from itertools import combinations


def compile_table(start, alphabet, output, delta):
    """返回初态编号为 0 的在线表。原进度 0 已终止，无后续输出约束。

    可达活进度为正整数，至多 n=6 个。对每个活进度 s 和字母表中
    至多 5 个输入 x，给定任务下标 output[s] 和后继 delta[s, x]。
    transitions 每行遵循 alphabet 的顺序。lower 是最大两两不兼容集大小。

    每个在线状态对应所有可能与之同步到达的原进度，允许块间重叠。
    同块输出相同，且每列的全部活后继必须落入某一个块，反过来这
    两条也足以构造在线表。按块数递增搜索，单点覆盖给出上界 n。
    候选块 m <= 2**n - 1，最多检查 sum(C(m, k), k=1..n) 个覆盖，
    每个覆盖至多做 5*k**2 次集合包含检查。
    """
    if len(alphabet) > 5:
        raise ValueError("最多支持 5 类输入")
    live, pending = set(), [start]
    while pending:
        s = pending.pop()
        if s == 0 or s in live:
            continue
        if s < 0 or len(live) >= 6:
            raise ValueError("可达活进度必须为正整数且至多 6 个")
        live.add(s)
        pending.extend(delta[s, x] for x in alphabet)
    if not live:
        return dict(blocks=[], actions=[], transitions=[], lower=0)

    states = sorted(live)
    subsets = [frozenset(group) for k in range(1, len(states) + 1)
               for group in combinations(states, k)]
    images = {
        b: [frozenset(delta[s, x] for s in b) - {0} for x in alphabet]
        for b in subsets if len({output[s] for s in b}) == 1
    }
    # 可兼容块的任意非空子集也可兼容。反复剔除会在未来发生冲突的块。
    while True:
        kept = {b: row for b, row in images.items()
                if all(not target or target in images for target in row)}
        if len(kept) == len(images):
            break
        images = kept

    lower = max(len(b) for b in subsets
                if all(frozenset(pair) not in images for pair in combinations(b, 2)))
    for k in range(lower, len(states) + 1):
        for cover in combinations(images, k):
            if set().union(*cover) != live:
                continue
            blocks = sorted(cover, key=lambda b: start not in b)
            # 空后继集合可转向任意块，统一选 0。
            rows = [[next((j for j, dst in enumerate(blocks) if target <= dst), None)
                     for target in images[b]] for b in blocks]
            if all(None not in row for row in rows):
                return dict(blocks=[sorted(b) for b in blocks],
                            actions=[output[min(b)] for b in blocks],
                            transitions=rows, lower=lower)
    raise AssertionError("单点覆盖必定闭合")
