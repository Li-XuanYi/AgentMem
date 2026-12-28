"""Transfer an already observed value. Only the one-word gate is fitted."""
from dataclasses import dataclass
import re

WORD = re.compile("[a-z]+")
IGNORE = {"", "?", "none", "unknown", "dontcare", "don't care", "not mentioned"}


@dataclass(frozen=True)
class Chance:
    turn: int
    index: int
    words: tuple
    sources: tuple
    value: str


def slot_key(domain,field,belief,slots):
    # Mirror RuleDST: unmapped "Day" / "People" fall back to lowercase book keys.
    k = slots.get(domain,{}).get(field,field)
    dest = belief[domain.lower()]
    if k in dest["semi"] or k in dest["book"]:
        return k
    if k and k.lower() in dest["book"]:
        return k.lower()
    return None


def opportunities(turn, acts, belief, slots):
    for index,(intent,domain,field,literal) in enumerate(acts):
        target = domain.lower()
        if intent.lower()!="inform" or target not in belief or field.lower()=="none":
            continue
        k = slot_key(domain,field,belief,slots)
        if not k or not isinstance(literal,str) or literal.lower() in IGNORE:
            continue
        tokens = set(WORD.findall(literal.lower()))
        named = (set(belief)-{target}) & tokens
        choices = {}
        for other,sections in belief.items():
            if target==other or (named and other not in named):
                continue
            for section in ("book","semi"):
                val = sections[section].get(k)
                if isinstance(val,str) and val.lower() not in IGNORE:
                    choices.setdefault(val,[]).append((other,section,k))
        if len(choices)==1 and literal not in choices:
            value,paths = next(iter(choices.items()))
            words = tuple(sorted(w for w in tokens if 2<=len(w)<=16))
            yield Chance(turn,index,words,tuple(paths),value)


def choose(credits):
    """credits consists of triples of signed gain, positive count and support."""
    if not credits:
        return ""
    winner = min(credits, key=lambda w:(-credits[w][0],-credits[w][1],credits[w][2],len(w),w))
    return winner if credits[winner][0]>0 else ""


def add(table,word,gain,n):
    previous = table.get(word,(0,0,0))
    table[word] = (previous[0]+gain,previous[1]+int(gain>0),previous[2]+n)


def takes(policy,event):
    if isinstance(policy,tuple):
        return policy == (event.turn,event.index)
    return policy=="*" or bool(policy and policy in event.words)


def equivalent(events,policy,other):
    return all(takes(policy,e)==takes(other,e) for e in events)
