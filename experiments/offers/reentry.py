"""Dissect the preplanned single-versus-all contrast. No additional policy fitting."""
from collections import Counter
import os

from .bind_run import TRAIN, dump, read
from .run import WORK


def measure(engine,rows):
    from .binding import run
    stats = Counter()
    repeat = []
    for row in rows:
        if not row["direct"]:
            continue
        seed,goal = row["seed"],row["goal"]
        _,base,original = run(engine,seed,"",goal)
        stats.update(bases=1,turns=base["turns"])
        candidates = [e for e in original if e.words]
        freq = Counter(w for e in candidates for w in e.words)
        for event,(words,local) in zip(candidates,row["local"],strict=True):
            key = event.turn,event.index
            _,single,events = run(engine,seed,key,goal)
            stats.update(singles=1,turns=single["turns"])
            assert list(event.words)==words and single["success"]-base["success"]==local
            for w in words:
                if freq[w]!=1:
                    stats["excluded_multiple_original_events"] += 1
                    continue
                # Only inspect the one-change path here, with no full-policy scores.
                later = next((e for e in events if (e.turn,e.index)>key and w in e.words),None)
                full,n = row["direct"][w]
                assert bool(later) == (n>1)
                stats["active_pairs"] += 1
                if later is None:
                    assert local==full
                    stats["no_second_trigger"] += 1
                    continue
                repeat.append(dict(seed=seed,first=event.turn,next=later.turn,
                                   full_triggers=n,single_gain=local,full_gain=full))
                stats.update(reentered=1,different=int(local!=full),
                             optimistic=int(local>full),pessimistic=int(local<full))
    return dict(counts=stats,examples=repeat)


if __name__=="__main__":
    if not __debug__ or os.getenv("PYTHONHASHSEED")!="0":
        raise RuntimeError("keep assertions on and set PYTHONHASHSEED=0")
    os.chdir(WORK)
    from .binding import build
    result = measure(build(),read(TRAIN))
    print(result["counts"])
    dump("reentry.json",result)
