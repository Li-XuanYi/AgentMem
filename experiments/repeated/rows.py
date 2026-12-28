"""Export offline residual jobs. The deployed controller never loads this file."""
import argparse
import json

from experiments.obligations import expert, game
from .audit import OLD, OUTPUT, check_cut
from .seam import verify_seam


FILE = OUTPUT/"rows.json"


def make():
    one = json.loads(OLD.read_text("utf8"))
    bundle = {}
    for label, base in (("optimum",expert),("registered",game)):
        policy, paths = base.baseline()
        for d in range(7,13):
            rows, scripts, worlds, names, blocks = game.cut(paths,d)
            old = one[label]["depths"][d-1]["adaptive"]
            result = []
            for i,board in enumerate(worlds):
                h = paths[board][1][:d]
                hid = names.index(h)
                assert (blocks[hid]>>i)&1
                result.append(dict(board=board, history=hid, clues="".join(map(str,h)),
                                   old=old["colors"][hid], script=list(scripts[i]),
                                   remaining={str(a):rows[i][a] for a in sorted(rows[i])}))
            bundle[label+str(d)] = result
    return bundle


def verify():
    saved = json.loads(FILE.read_text("utf8"))
    assert saved == make()
    cuts = json.loads((OUTPUT/"cuts.json").read_text("utf8"))
    cases = json.loads((OUTPUT/"search.json").read_text("utf8"))
    for name, cut in cuts.items():
        jobs = saved[name]
        layout = [game.BOARDS[r["board"]] for r in jobs]
        rows = [{int(a):v for a,v in r["remaining"].items()} for r in jobs]
        for i,(row,mines) in enumerate(zip(rows,layout)):
            for a,v in row.items():
                assert a not in mines
                assert v==sum(max(abs(a//4-m//4),abs(a%4-m%4))==1 for m in mines)
            assert sorted(jobs[i]["script"])==sorted(row)
        def partition(field):
            bins = {}
            for i,job in enumerate(jobs):
                key = job[field]
                bins[key] = bins.get(key,0) | (1<<i)
            return [bins[j] for j in range(len(bins))]
        blocks,groups = partition("history"),partition("old")
        case, = [x for x in cases if x["prefix"]+str(x["depth"])==name and x["k"]==8]
        used = check_cut(rows,blocks,groups,cut,8)
        print(name, len(jobs), used, verify_seam(rows,groups,case))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    if parser.parse_args().export:
        parts = [json.dumps(k)+":[\n"+",\n".join(json.dumps(r,separators=(",",":"))
                 for r in v)+"\n]" for k,v in make().items()]
        FILE.write_text("{\n"+",\n".join(parts)+"\n}\n","utf8")
    verify()
