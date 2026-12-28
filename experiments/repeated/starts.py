"""Five additional starts of the repair comparison. Identical 4,000-query budgets."""
import json
from .repair import retune
from .fixed import PLANNERS
from .audit import OUTPUT


def run():
    old = json.loads((OUTPUT/"fixed.json").read_text("utf8"))
    all_runs = []
    for seed in range(53,58):
        for label,planner in PLANNERS.items():
            for keep in (True,False):
                v = retune(label,planner,old[label]["program"],keep,seed=seed)
                print(seed,label,keep,v["repaired"],v["harmed"],v["score"]["wins"],flush=True)
                all_runs.append(dict(seed=seed,protect=keep,**v))
    (OUTPUT/"starts.json").write_text(json.dumps(all_runs)+"\n","utf8")


if __name__=="__main__":
    run()
