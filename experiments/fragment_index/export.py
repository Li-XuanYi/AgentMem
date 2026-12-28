"""Publish only aggregate records. Run after all studies and diagnostic scripts."""
import json
from pathlib import Path

from .data import ROOT, read
from .run import HERE, checksum


# No raw texts, query IDs, rankings, reading packets, vectors, databases or labels.
FILES = ("build", "costs", "encode", "fit", "reads", "summary", "limits",
         "read_caps", "compact", "budget_bound", "delivery", "beam/limits", "beam/encoding", "beam/measurements",
         "beam/summary")


def manifest():
    seen = {}
    for filename in ("fit.seal", "build.seal", "bounded.seal", "predict.seal", "beam/seal"):
        for name, digest in read(ROOT/(filename+".json")).items():
            path = Path(name).resolve()
            local = path.relative_to(Path.cwd().resolve()).as_posix()
            if local not in seen:
                seen[local] = checksum(path)
            if seen[local] != digest:
                raise ValueError(f"mismatch in {filename}: {local}")
    for path in (ROOT/"slim.bin", ROOT/"slim_top5.json", *HERE.glob("*.py"),
                 *HERE.glob("*.md")):
        local = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        seen[local] = checksum(path)
    return seen


def main():
    hashes = manifest()
    bundle = {file: read(ROOT/(file+".json")) for file in FILES}
    if bundle["compact"]["slim_sha256"] != checksum(ROOT/"slim.bin"):
        raise ValueError("inconsistent slim index")
    if not (bundle["summary"]["native_evaluations"] == 419*32
            and bundle["compact"]["identical_orders"] == 500
            and bundle["beam/summary"]["eligible"] == 354):
        raise ValueError("incomplete reporting")
    out = HERE / "results"
    # Original stage seals include local machine paths. Keep only hashes.
    bundle["manifest"] = dict(sha256=hashes)
    for name, obj in bundle.items():
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        if any(marker in text for marker in (":/", ":\\", '"question_id"', '"haystack_sessions"',
                                              '"answer_session_ids"', '"conversation"')):
            raise ValueError(f"disallowed field or local path in {name}")
        path = out/(name+".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((text+"\n").encode("utf-8"))
    print("Verified paths", len(hashes), "aggregate files", len(bundle))


if __name__ == "__main__":
    main()
