"""Fetch the pinned ConvLab-2 subset without modifying the user's environment."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
UPSTREAM = json.loads((HERE / "upstream.json").read_text(encoding="utf8"))
CHECKOUT = HERE.parents[1] / ".aris" / "conv42"


def verify(fetch=False):
    root = "https://raw.githubusercontent.com/{repository}/{revision}/".format(**UPSTREAM)
    for name, digest in UPSTREAM["sha256"].items():
        target = CHECKOUT / name
        if not target.exists() and fetch:
            with urlopen(root+name, timeout=90) as f:
                data = f.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"unexpected upstream file: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"upstream file changed: {name}")
    return CHECKOUT


if __name__ == "__main__":
    print(verify(fetch=True))
