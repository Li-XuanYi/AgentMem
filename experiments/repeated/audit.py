"""Verify certificates and execute programs. Neither the program nor its decoder sees a board."""
from itertools import combinations, product
import csv
import json
from pathlib import Path

from experiments.obligations import expert, game, native, reference
from experiments.obligations.core import indices
from .seam import verify_seam
from .project import advance, options
from .study import OLD, original

OUTPUT = Path(__file__).parent / "results"


def packed(program, k):
    """One byte per initial history, four bytes per state in each layer."""
    assert all(type(c) is int and 0 <= c < k for c in program["codes"])
    table = bytearray()
    for layer in program["layers"]:
        assert len(layer) == k
        for a, r0, r1, r2 in layer:
            assert type(a) is int and 0 <= a < 16
            assert all(type(c) is int and 0 <= c < k for c in (r0,r1,r2))
            table.extend((a,r0,r1,r2))
    return bytes(program["codes"]), bytes(table)


def play(table, clock, k, code):
    """The only worker state across calls is code. The environment supplies the clock."""
    offset = 4 * (clock*k + code)
    return table[offset], table[offset+1:offset+4]


def execute(policy, paths, depth, program, k):
    codebook, table = packed(program, k)
    assert len(table) == (14-depth)*k*4
    all_histories = sorted({h[:depth] for moves,h in paths if len(h)==14})
    writer = dict(zip(all_histories, codebook, strict=True))
    episodes = []
    for safe in game.SAFE:
        trace, opened, clues, ticks = [], set(), (), 0
        for t in range(14):
            if t < depth:
                a = policy[clues]
            else:
                if t == depth:
                    z = writer.get(clues, 0)
                    del clues
                a, replies = play(table, t-depth, k, z)
            trace.append(a)
            if a not in safe:
                ticks -= 96
                break
            ticks += -7 if a in opened else 12
            opened.add(a)
            if t < depth:
                clues += (safe[a],)
            else:
                z = replies[safe[a]]
        episodes.append((tuple(trace), ticks/168, len(opened)==14))
    return episodes


def score(prefix, policy, paths, name, depth, program, k):
    episodes = execute(policy,paths,depth,program,k)
    steps = native.verify(native.corpus(), episodes)
    wins = {i for i,e in enumerate(episodes) if e[2]}
    protected = {i for i,p in enumerate(paths) if len(p[1])==14}
    exact = sum(episodes[i][0] == paths[i][0] for i in protected)
    return dict(prefix=prefix, start=depth, method=name, k=k,
                initial=len(set(program["codes"])), steps=steps, wins=len(wins), exact=exact,
                lost=len(protected-wins), rescued=len(wins-protected),
                reward=round(sum(e[1] for e in episodes)/120,9),
                history_values=len(program["codes"]), table_bytes=4*k*(14-depth),
                mask=hex(sum(1<<i for i in wins)))


def check_cut(rows, blocks, groups, cut, k):
    """Every combination of admissible first actions gets an explicit next-layer clique."""
    for part in cut["components"]:
        assert part and len(set(part))==len(part)
        assert all(type(i) is int and 0 <= i < len(rows) for i in part)
    considered = [sum(1<<i for i in component) for component in cut["components"]]
    assert all(any(m & g == m for g in groups) for m in considered)
    assert all(a & b == 0 for a,b in combinations(considered,2))
    wanted = set(product(*options(rows, considered)))
    assert wanted
    for act, clique in cut["witnesses"]:
        wanted.remove(tuple(act))
        _, atoms, local = advance(rows,considered,act)
        remaining = []
        for h,(m,a) in enumerate(zip(considered,act)):
            for i in indices(m):
                remaining.append({b:r for b,r in rows[i].items() if b!=a})
        assert len(remaining)==len(local)
        assert len({tuple(x) for x in clique})==k+1
        for x,y in combinations(clique,2):
            pair = atoms[tuple(x)] | atoms[tuple(y)]
            assert not reference.feasible(tuple(remaining[i] for i in indices(pair)))
    assert not wanted
    # Number of public histories sufficient for this certificate.
    return sum(bool(sum(considered) & b) for b in blocks)


def validate(out=OUTPUT, use_native=True):
    archive = json.loads(OLD.read_text("utf8"))
    cuts = json.loads((out/"cuts.json").read_text("utf8"))
    search = json.loads((out/"search.json").read_text("utf8"))
    data = {"optimum":expert.baseline(), "registered":game.baseline()}
    checked, results, seen = {}, [], set()
    for record in search:
        label,d,k = record["prefix"],record["depth"],record["k"]
        policy, paths = data[label]
        rows,_,worlds,names,blocks = game.cut(paths,d)
        groups = original(rows,blocks,archive[label]["depths"][d-1])
        for method in ("direct","frozen","projected","six_first"):
            if method not in record or record[method]["status"]!="sat":
                continue
            # The frozen probe is always evaluated with 8 states.
            width = 8 if method=="frozen" else k
            key = (label,d,width,method)
            if key in seen:
                continue
            seen.add(key)
            program = record[method]["program"]
            if method=="six_first":
                assert len(set(program["codes"]))<=6
            if method=="frozen":
                for g in groups:
                    assert len({c for b,c in zip(blocks,program["codes"]) if b & g})==1
            if use_native:
                s = score(label,policy,paths,method,d,program,width)
                assert s["lost"]==0
                results.append(s)
            else:
                actual = execute(policy,paths,d,program,width)
                assert all(actual[i][2] for i in worlds)
        if k==8 and label+str(d) in cuts:
            cut = cuts[label+str(d)]
            assert verify_seam(rows, groups, record) > k
            histories = check_cut(rows, blocks, groups, cut, k)
            checked[label+str(d)] = (histories,len(blocks),len(cut["witnesses"]))
    assert checked.keys()==cuts.keys()
    repair = json.loads((out/"repair.json").read_text("utf8"))
    for kind in ("fixed","construct"):
        file = out/(kind+".json")
        raw = json.loads(file.read_text("utf8"))
        for label,(policy,paths) in data.items():
            program = raw[label]["program"]
            if use_native:
                s = score(label,policy,paths,kind,7,program,8)
                if kind=="construct":
                    assert raw[label]["wins"]==s["wins"]-s["rescued"]
                else:
                    assert raw[label]["identical"]==s["exact"]
                results.append(s)
            else:
                episodes = execute(policy,paths,7,program,8)
                assert len(episodes)==120
    for label,(policy,paths) in data.items():
        for name,record in repair[label].items():
            program = record["program"]
            if use_native:
                s = score(label,policy,paths,"repair",7,program,8)
                assert s==record["score"]
                results.append(dict(s,method=name))
            else:
                actual = execute(policy,paths,7,program,8)
                assert int(record["score"]["mask"],16)==sum(1<<i for i,e in enumerate(actual) if e[2])
    if use_native:
        with (out/"audit.csv").open("w",encoding="utf8",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=results[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    return checked, results


if __name__=="__main__":
    summary, scores = validate()
    print(summary)
    print(len(scores),"policies,",sum(r["steps"] for r in scores),"steps")
