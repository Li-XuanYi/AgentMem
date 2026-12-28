"""Check continuous handoffs and saved negative certificates without optimizer dependencies."""
from itertools import product
from importlib.util import find_spec
import csv
import json
import unittest

from experiments.obligations import expert, game
from experiments.obligations.run import compare
from experiments.repeated import audit, grow, sat


class TestRepeated(unittest.TestCase):
    def test_negative_certificates(self):
        groups, _ = audit.validate(use_native=False)
        self.assertEqual(len(groups),7)
        self.assertEqual(groups["optimum10"],(15,96,24))
        self.assertEqual(groups["optimum7"],(24,54,96))
        self.assertEqual(groups["registered7"],(22,95,2))

    def test_ledger(self):
        with (audit.OUTPUT/"audit.csv").open(encoding="utf8") as f:
            data = list(csv.DictReader(f))
        self.assertEqual(len(data),25)
        for label in ("optimum","registered"):
            entries = {r["method"]: r for r in data if r["prefix"]==label and r["start"]=="7"}
            old = int(entries["fixed"]["mask"],16)
            for key,r in entries.items():
                m = int(r["mask"],16)
                self.assertEqual(int(r["wins"]),m.bit_count())
                self.assertEqual(int(r["table_bytes"]),224)
                if key=="protect":
                    self.assertFalse(old & ~m)
                    self.assertEqual(int(r["exact"]),old.bit_count())
                if key=="construct":
                    expected = (25,11) if label=="optimum" else (23,6)
                    self.assertEqual(((m & ~old).bit_count(),(old & ~m).bit_count()),expected)

    def test_worker_and_archive(self):
        archive = json.loads((audit.OLD.parent/"teacher.json").read_text("utf8"))
        for label,base in (("optimum",expert),("registered",game)):
            p,paths=base.baseline()
            rows,_,worlds,_,blocks=game.cut(paths,7)
            for method in ("fixed","construct"):
                data=json.loads((audit.OUTPUT/(method+".json")).read_text("utf8"))[label]
                program=data["program"]
                episodes=audit.execute(p,paths,7,program,8)
                ids={worlds[i] for i in grow.wins(rows,blocks,program)}
                self.assertEqual(ids,{i for i,e in enumerate(episodes) if e[2]})
                lower=compare(episodes,archive)["lower"]
                if method=="construct":
                    self.assertEqual(lower["success"],1577 if label=="optimum" else 1046)
                    self.assertGreater(lower["gain"],0)
                with self.assertRaises(AssertionError):
                    audit.packed(dict(program,codes=[8]),8)

    def test_additional_starts(self):
        records=json.loads((audit.OUTPUT/"starts.json").read_text("utf8"))
        initial=json.loads((audit.OUTPUT/"fixed.json").read_text("utf8"))
        self.assertEqual(len(records),20)
        for label,base in (("optimum",expert),("registered",game)):
            p,paths=base.baseline()
            old=audit.execute(p,paths,7,initial[label]["program"],8)
            before={i for i,e in enumerate(old) if e[2]}
            seen=set()
            for row in records:
                if row["score"]["prefix"]!=label:
                    continue
                after=audit.execute(p,paths,7,row["program"],8)
                wins={i for i,e in enumerate(after) if e[2]}
                seen.add((row["seed"],row["protect"]))
                self.assertEqual((len(wins),len(wins-before),len(before-wins)),
                                 (row["score"]["wins"],row["repaired"],row["harmed"]))
                if row["protect"]:
                    self.assertTrue(before < wins)
                else:
                    self.assertGreaterEqual(len(wins),len(before))
            self.assertEqual(seen,set(product(range(53,58),(False,True))))

    def test_constant_alphabet_construction(self):
        # A controller clock identifies the current chunk. Route bits never
        # affect equality. Check both values at each probe independently.
        for n in range(1,6):
            m=(n+2)//3
            for x,y in product(range(1<<n),repeat=2):
                state=0
                for t in range(4*n):
                    block,j=divmod(t,n)
                    bit=((x,y)[block%2]>>j)&1
                    chunk,offset=divmod(j,m)
                    if state < 1<<m and chunk==block:
                        state=(state & ~(1<<offset)) | (bit<<offset)
                    elif state < 1<<m and chunk==block-1 and (state>>offset)&1!=bit:
                        state=1<<m
                    for route in (0,1):
                        code=state*2+route
                        self.assertLess(code,2*((1<<m)+1))
                        self.assertEqual(divmod(code,2),(state,route))
                self.assertEqual(state < 1<<m, x==y)

    @unittest.skipUnless(find_spec("pysat"),"requires python-sat")
    def test_cross_group_cut(self):
        rows=[{0:0,2:0},{0:1,1:0},{1:0,2:1},{0:0,2:0}]
        blocks=[1,2,4,8]
        for ties in ((),((0,1),),((2,3),),((0,1),(2,3))):
            for projected in ((),((0,1),(2,3))):
                rr=sat.solve(rows,blocks,2,ties=ties,projected=projected)
                self.assertEqual(rr["status"],"unsat" if len(ties)==2 else "sat")
                if len(ties)<2:
                    self.assertEqual(grow.wins(rows,blocks,rr["program"]),set(range(4)))
