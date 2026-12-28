"""Offline contracts and recomputation. No simulator downloads during tests."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.offers import bind_run
from experiments.offers.fit import fit
from experiments.offers.identity import EMPTY, project, write, audit
from experiments.offers.reference import opportunities, choose, equivalent
from experiments.offers.score import OUT, pair


class OfferTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"Ref":"000","name":"one","phone":"001"},
                     {"Ref":"001","name":"two","phone":"002"}]
        self.tables = {"Hotel":self.rows}
        self.name = [["Recommend","Hotel","Name","two"]]
        self.question = {("Hotel","Phone")}
        self.mapping = {"Hotel":{"Name":"name","Phone":"phone"}}
        self.register = write("spoken",EMPTY,self.name,self.tables)
        self.reply = [["Inform","Hotel","Phone","001"],["Book","Booking","Ref","000"]]

    def project(self,mode,reply=None,tables=None):
        return project(mode,self.register,self.reply if reply is None else reply,
                       tables or self.tables,self.question,"Hotel",self.mapping)

    def test_real_offer_and_booking(self):
        self.assertEqual(self.register,bytes([0,2,0]))
        out, memory, uses = self.project("spoken")
        self.assertEqual([a[3] for a in out],["002","001"])
        self.assertEqual(memory,self.register)
        checks,missing = audit(out,self.tables,{"Hotel":(2,1)},uses,self.reply,
                               "Hotel",self.question,self.mapping)
        self.assertTrue(all(r.matches and r.value_changed for r in checks))
        self.assertEqual((len(checks),missing),(2,[]))
        self.assertEqual(self.reply[0][-1],"001")
        self.assertEqual(write("first",EMPTY,self.name,self.tables),EMPTY)

    def test_missing_source_and_invalidation(self):
        data = [["Inform","Hotel","Phone","unknown"]]
        out,_,uses = self.project("spoken",data)
        self.assertEqual((out,uses),(data,[]))
        _,missing = audit(out,self.tables,{"Hotel":(2,1)},uses,data,
                          "Hotel",self.question,self.mapping)
        self.assertEqual(missing,["unknown"])
        out,reg,_ = self.project("spoken",tables={"Hotel":self.rows[:1]})
        self.assertEqual((out,reg),(self.reply,EMPTY))

    def test_no_write_vs_clearing(self):
        first = [["Recommend","Hotel","Name","one"]]
        previous = write("spoken",EMPTY,first,self.tables)
        skip = write("spoken",previous,self.name,self.tables,omit="Hotel")
        clear = write("spoken",previous,self.name,self.tables,omit="Hotel",clear=True)
        self.assertEqual(skip,previous)
        self.assertEqual(clear,EMPTY)
        self.assertNotEqual(clear,skip)

    def test_no_lookahead_and_explicit_source(self):
        state = {"train":{"semi":{"day":"monday"},"book":{}},
                 "hotel":{"semi":{},"book":{"day":""}},
                 "restaurant":{"semi":{},"book":{"day":"friday"}}}
        acts = [["Inform","Hotel","Day","the same day"]]
        self.assertEqual(list(opportunities(2,acts,state,{})),[])
        acts[0][-1] += " as the train"
        event, = opportunities(2,acts,state,{})
        self.assertEqual((event.sources,event.value),((("train","semi","day"),),"monday"))
        self.assertTrue(equivalent([event],"same","train"))
        self.assertFalse(equivalent([event],"","train"))
        self.assertTrue(equivalent([event],(2,0),"same"))
        self.assertEqual(state["hotel"]["book"]["day"],"")
        acts[0][0] = "Request"
        self.assertEqual(list(opportunities(2,acts,state,{})),[])

    def test_negative_and_ties(self):
        self.assertEqual(choose({"bad":(-1,1,3),"tie":(0,0,2)}),"")
        self.assertEqual(choose({"aa":(1,1,2),"zzz":(1,1,1),"aaa":(1,1,1)}),"aaa")
        row = dict(seed=0,goal="none",base=3,local=[(["lost"],-1)],
                   direct={"lost":(-1,1)},single_cost={"turns":3},full_cost={"turns":4})
        learned = fit([row])
        self.assertEqual(learned["policies"]["local"],"")
        self.assertEqual(learned["costs"]["prefix"],0)

    def test_cache_binds_code_run_and_policy(self):
        seeds = range(16)
        with TemporaryDirectory() as tmp, patch.object(bind_run,"CACHE",Path(tmp)):
            rules = {"code":"east"}
            meta = dict(bind_run.signature(seeds,rules),run="x")
            data = json.dumps(dict(meta=meta,rows=[{"seed":i} for i in seeds])).encode()
            path = Path(tmp)/"0.json"
            path.write_bytes(data)
            manifest = {"run":"x","hashes":{"0":sha256(data).hexdigest()}}
            (Path(tmp)/"complete-0.json").write_text(json.dumps(manifest),encoding="utf8")
            self.assertEqual(len(bind_run.read(seeds,rules)),16)
            with self.assertRaises(ValueError):
                bind_run.read(seeds,{"code":"west"})
            path.write_bytes(data+b" ")
            with self.assertRaises(ValueError):
                bind_run.read(seeds,rules)

    def test_recompute_both_primary_comparisons(self):
        for table,stats,method in (("episodes","summary","spoken"),("binding","binding","local")):
            result = json.loads((OUT/(stats+".json")).read_bytes())
            primary = (result["comparisons"]["official"]["primary"] if table=="episodes"
                       else result["primary"])
            arms = {}
            with (OUT/(table+".csv")).open(encoding="utf8",newline="") as f:
                for row in csv.DictReader(f):
                    rows = arms.setdefault(row["arm"],{})
                    seed = int(row["seed"])
                    self.assertNotIn(seed,rows)
                    rows[seed] = {"success":int(row["success"])}
            base = arms["official"]
            self.assertEqual(len(base),1024)
            self.assertEqual(base.keys(),arms[method].keys())
            paired = pair([arms[method][s] for s in sorted(base)],[base[s] for s in sorted(base)])
            self.assertEqual(paired,{k:primary[k] for k in paired})
            if method=="local":
                self.assertEqual(arms["local"],arms["known"])
                self.assertEqual(arms["local"],arms["direct"])
                self.assertEqual(paired["exact_p"],2**-13)
