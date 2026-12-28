"""Only after scoring inputs are fixed, export the BEAM citations across environments."""
from experiments.fragment_index import beam_data
from experiments.fragment_index.data import read, save
from .inputs import ROOT


def main():
    if not (ROOT/"predict.seal.json").exists():
        raise ValueError("freeze predictions first")
    refs = beam_data.load(annotate=True, unit="message")
    save(ROOT/"beam_refs.json", refs)
    if read(ROOT/"beam_refs.json") != refs:
        raise ValueError("citation mismatch")


if __name__ == "__main__":
    main()
