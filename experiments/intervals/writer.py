"""A writer sees the current session, a bounded record ledger and frozen weights."""
from dataclasses import dataclass
import re
import struct

import numpy as np

HEADER = 1024
FRAME = struct.Struct(">HHH")
COUNT = 96
RIDGE = 8.
WORD = re.compile(r"\w+")
STOP = set("a an the of is i me and for my with so at to on this that in it was have you your".split())


@dataclass(frozen=True)
class Turn:
    index: int
    session: int
    text: str

    @property
    def size(self):
        return FRAME.size+len(self.text.encode())

    def serialize(self):
        raw = self.text.encode()
        return FRAME.pack(self.index,self.session,len(raw))+raw


def decode(payload):
    cursor = HEADER
    while cursor < len(payload):
        idx,group,length = FRAME.unpack_from(payload,cursor)
        cursor += FRAME.size
        if cursor+length > len(payload):
            raise ValueError("incomplete record")
        yield Turn(idx,group,payload[cursor:cursor+length].decode())
        cursor += length


def describe(turn):
    owner, text = turn.text.split(": ",1)
    words = WORD.findall(text.casefold())
    distinct = set(words)
    def any_word(s):
        return bool(distinct.intersection(s.split()))
    first = any_word("i my me mine myself we us our")
    second = any_word("you your yours")
    q = "?" in text
    date = any_word("yesterday today last recently tomorrow next ago just weekend week years month year")
    love = any_word("like love enjoy favorite always prefer")
    verbs = any_word("am started went made been got bought did saw had took moved tried gave visited found")
    return np.asarray([
        1.,(np.log(turn.size)-5), min(3.,len(words)/25), min(2.,len(distinct-STOP)/12),
        first,second,q,"!" in text,first and not q,first and not second,
        first and second,second and not first, date,love,verbs,
        any_word("happy excited proud feel hope want plan planning going"),
        any_word("cool great glad awesome thanks amazing nice wow good sounds"),
        any_word("who what why when how where which"),
        any_word("friend friends son daughter family wife husband dad mom kids"),
        any_word("work school job college university book books"),
        any_word("but because since while if before after"),
        any_word("hi hey hello bye"),
        any(c.isdigit() for c in text), min(3,sum(t[0].isupper() and t!="I" for t in text.split()[1:])),
        min(3,text.count(".")),len(distinct)/(len(words)+1),
        bool(words and words[0] in ("i","my","we","yesterday","last")),
        np.log1p(turn.index)/6,
    ],float), owner, distinct-STOP


class Live:
    """Decoded features exist only within one call. All can be rebuilt from stored bytes."""
    def __init__(self,turns):
        self.turns = turns
        self.ids = np.array([t.index for t in turns])
        self.sessions = np.array([t.session for t in turns])
        self.sizes = np.array([t.size for t in turns])
        items = [describe(t) for t in turns]
        self.x = np.array([x[0] for x in items])
        self.owner = np.array([x[1] for x in items])
        self.words = [x[2] for x in items]

    def relations(self, a, b):
        dist = np.abs(self.ids[a]-self.ids[b])
        near = (self.sessions[a]==self.sessions[b])
        same = self.owner[a]==self.owner[b]
        overlap = np.array([len(self.words[i]&self.words[j]) /
                            max(1,len(self.words[i]|self.words[j])) for i,j in zip(a,b)])
        return np.column_stack((self.x[a,0], same, near, (dist==1)&near, 1/(1+dist),
                                self.ids[a]>self.ids[b], overlap, overlap*same, overlap*near,
                                self.x[a,4]*self.x[b,6], self.x[a,6]*self.x[b,4],
                                self.x[a,4]*self.x[b,4], self.x[a,12]*self.x[b,12],
                                (self.sizes[a]-self.sizes[b])/200,
                                np.abs(self.sizes[a]-self.sizes[b])/200))


def capacity(budget):
    return COUNT if budget==0 else budget-HEADER


def propose(live, weights, mode, budget):
    cost = live.sizes if budget else np.ones_like(live.sizes)
    if mode=="fifo":
        priority = live.ids
    elif mode=="short":
        priority = -live.sizes
    elif mode=="random":
        # Each turn gets a reproducible independent priority, never redrawn.
        priority = np.random.default_rng(5400).random(live.ids.max()+1)[live.ids]
    else:
        score = live.x @ weights
        priority = score if mode=="raw" else score/cost
    remaining = capacity(budget)
    chosen = []
    for j in np.lexsort((live.ids,-priority)):
        if cost[j]<=remaining:
            chosen.append(j)
            remaining -= cost[j]
    keep = np.sort(np.asarray(chosen,int))
    return keep, np.setdiff1d(np.arange(len(cost)),keep), remaining


def options(live,keep,outs,remaining,budget):
    if budget:
        ok = live.sizes[outs,None] <= live.sizes[keep][None,:]+remaining
    else:
        ok = np.ones((len(outs),len(keep)),bool)
    i,j = np.where(ok)
    a,b = outs[i],keep[j]
    return i,j,a,b,live.relations(a,b)


def swaps(live,keep,outs,remaining,budget,coeff,limit):
    i,j,a,b,links = options(live,keep,outs,remaining,budget)
    if not len(a):
        return keep,[]
    incoming,outgoing,relation = coeff
    val = live.x[a] @ incoming + live.x[b] @ outgoing + links @ relation
    selected = set(keep)
    changes = []
    for k in np.argsort(-val,kind="stable"):
        if val[k]<=0 or len(changes)>=limit:
            break
        if a[k] in selected or b[k] not in selected:
            continue
        delta = int(live.sizes[b[k]]-live.sizes[a[k]]) if budget else 0
        if delta+remaining<0:
            continue
        remaining += delta
        selected.add(a[k])
        selected.remove(b[k])
        changes.append((int(i[k]),int(j[k])))
    return np.array(sorted(selected)),changes


def step(previous,session,policy,budget):
    """No old indices can be dereferenced here. New turns must be passed by value."""
    mode,weights,coeff,limit = policy
    live = Live(list(decode(previous))+list(session))
    keep,outs,remaining = propose(live,weights,mode,budget)
    selected,changes = keep,[]
    if coeff is not None and len(keep) and len(outs):
        selected,changes = swaps(live,keep,outs,remaining,budget,coeff,limit)
    serialized = [weights] + ([] if coeff is None else list(coeff))
    params = np.concatenate(serialized).astype("<f4").tobytes()
    prefix = struct.pack("<HHH",len(params),len(selected),limit)+mode.encode().ljust(16)+params
    if len(prefix)>HEADER:
        raise ValueError("model header overflow")
    state = prefix.ljust(HEADER,b"\0")+b"".join(live.turns[j].serialize() for j in selected)
    if (budget and len(state)>budget) or (not budget and len(selected)>COUNT):
        raise ValueError("capacity exceeded")
    return state,(live,keep,outs,remaining,changes)


def run(sessions,policy,budget,audit=None):
    state = bytes(HEADER)
    peak = 0
    sizes = []
    for session in sessions:
        state,record = step(state,session,policy,budget)
        peak = max(peak,len(state))
        sizes.append(len(state))
        if audit is not None:
            audit(*record)
    return [t.index for t in decode(state)],dict(peak=peak,final=len(state),sizes=sizes)
