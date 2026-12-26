"""A persistent, rare early write with an externally chosen late test.
The total score difference is 1/t. This is a constructed retention check.
"""
from decision import Retrospective
from random import Random
import json


def run():
    rng=Random(3859)
    steps=100000
    cap=9
    bank=Retrospective(0,cap,64)
    rare=137
    # Nine memory fields. Eight are regularly overwritten. One changes once.
    for i in range(1,steps+1):
        if i==rare:
            bank.add(lambda s:s|256,"exception")
        else:
            slot=rng.randrange(8)
            bit=1<<slot
            value=bit*rng.randrange(2)
            bank.add(lambda s,bit=bit,value=value:(s&~bit)|value,slot)
    ticket=bank.ticket()
    for i in range(1000):
        bank.add(lambda s:0,"reset")
    result=bank.estimate(ticket,lambda s:float((s&256)==0))
    assert bank.main==0 and bank.overflow is None and not bank.hist
    assert result["exception"]==1/steps
    expected=1-(1-1/steps)**cap
    return dict(read_at=steps,credit_arrived_at=bank.t,edit=rare,peak=bank.max_live,
                distinct_at_read=len(ticket[1]),after_reset=len(bank.hist),
                group_weighted_gain=result["exception"],
                iid_chance_to_keep_rare=expected)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(run(),indent=2))
