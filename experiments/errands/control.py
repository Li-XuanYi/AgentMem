"""Post-selection controls on the same maps, five actions after the meeting."""
from contextlib import redirect_stdout
import json
import os

from .certify import certify
from .meet import compare
from .run import LEVELS, OUT
from .screen import LOCAL

MOVE = {466044:"RFFLL",470410:"LLFRR"}


def main():
    data = json.loads((LOCAL/"matched.json").read_bytes())
    result = {}
    for label,items in data.items():
        for r in items:
            if r["seed"] not in MOVE:
                continue
            tail = MOVE[r["seed"]]
            with open(os.devnull,"w") as sink,redirect_stdout(sink):
                x,a,b = compare(LEVELS[label][0],r["seed"],r["with_b"]+tail,
                                r["without_b"]+tail,extra=len(tail))
                x["extension"] = tail
                x["certification"] = certify(a,b,5)
            result[label] = x
            print(label,x["certification"],flush=True)
    (OUT/"control.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
