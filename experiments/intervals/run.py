"""Freeze each whole held-out conversation's archive before scoring retrieval."""
from collections import Counter
import argparse
from time import perf_counter
import numpy as np

from experiments.exchange import native
from experiments.fragment_index.data import read, save
from experiments.fragment_index.run import checksum
from experiments.onebit.features import owners, BASE
from .encode import ROOT
from .credit import Game
from .learn import fit_fold, signals
from .writer import run,Turn

PRIMARY = 16384
BUDGETS = [PRIMARY,8192,32768,0]
SECOND = ["cite","binary","fifo","A","positive","shapley","C","add","direct","full"]
REPORTS = ROOT/"reports"


def corpus():
    meta = read(BASE/"encoding.json")
    for key in ("vectors.npy","vocab.json","packets.json"):
        if checksum(BASE/key)!=meta["files"][key]:
            raise ValueError("changed upstream embedding cache")
    if checksum(ROOT/"named.npy")!=read(ROOT/"dense.json")["digest"]:
        raise ValueError("changed named embedding cache")
    questions = read(BASE/"packets.json")["train"]
    vectors = np.load(BASE/"vectors.npy",mmap_mode="r",allow_pickle=False)
    vocab = read(BASE/"vocab.json")
    doc_vectors = np.load(ROOT/"named.npy",allow_pickle=False).astype(float)
    sessions,scores,games = [],[],[]
    cur = 0
    for raw,packet,rows in zip(owners(),questions,native.original(),strict=True):
        if packet["docs"]!=[t for _,t in raw] or len(packet["queries"])!=len(rows):
            raise ValueError("corpus alignment")
        j = 0
        episode = []
        for session,length in enumerate(packet["lengths"]):
            episode.append([Turn(i,session,f"{raw[i][0]}: {raw[i][1]}") for i in range(j,j+length)])
            j += length
        if j!=len(raw):
            raise ValueError("invalid session boundaries")
        sessions.append(episode)
        q = vectors[[vocab[t] for t in packet["queries"]]].astype(float)
        # Each dot product is independent of every other entry, even under eviction.
        z = np.einsum("ik,jk->ij",q,doc_vectors[cur:cur+j],optimize=False)
        cur += j
        scores.append(z)
        games.append(Game.from_scores(z,[g for _,_,g in rows]))
    if cur!=len(doc_vectors):
        raise ValueError("unexpected number of turns")
    return sessions,scores,games


def manifests(sessions,games,budget,fixed):
    stats = [signals(sum(groups,[]),game,budget) for groups,game in zip(sessions,games)]
    stores,usage,training = {},{},[]
    for held in range(10):
        # Replace the held-out problem and all its label summaries by empty entries.
        old = [None if i==held else g for i,g in enumerate(games)]
        safe_stats = [None if i==held else t for i,t in enumerate(stats)]
        policies,counts = fit_fold(sessions,old,safe_stats,held,budget)
        training.append(counts)
        if budget==PRIMARY:
            fixed.append(policies["A"])
        elif budget:
            policies["transfer"] = fixed[held]
        for name,policy in policies.items():
            store,report = run(sessions[held],policy,budget)
            stores.setdefault(name,[]).append(store)
            usage.setdefault(name,[]).append(report)
        stores.setdefault("full",[]).append([t.index for s in sessions[held] for t in s])
    return dict(stores=stores,usage=usage,teachers=training,background=[s[-1] for s in stats])


def retrieve(scores,stores):
    predicted = {}
    for name,groups in stores.items():
        all_rows = []
        for z,selected in zip(scores,groups,strict=True):
            ids = np.array(sorted(selected))
            if len(ids)<10 or len(set(selected))!=len(ids):
                raise ValueError("unexpected archive size")
            idx = np.argsort(-z[:,ids],axis=1,kind="stable")[:,:10]
            all_rows.extend(ids[idx].tolist())
        predicted[name] = all_rows
    return predicted


def freeze():
    sessions,scores,games = corpus()
    fixed = []
    files = []
    for budget in BUDGETS:
        start = perf_counter()
        archive = manifests(sessions,games,budget,fixed)
        dest = ROOT/f"archive{budget}.json"
        save(dest,archive)
        files.append(dest)
        predicted = retrieve(scores,read(dest)["stores"])
        dest = ROOT/f"picks{budget}.json"
        save(dest,predicted)
        files.append(dest)
        if budget==PRIMARY:
            dest = ROOT/"shortlist.json"
            save(dest,{m:predicted[m] for m in SECOND})
            files.append(dest)
        print(budget,"frozen",round(perf_counter()-start,1),flush=True)
    save(ROOT/"manifest.json",{f.name:checksum(f) for f in files})


def grade():
    from .evaluate import evaluate,compare
    files = read(ROOT/"manifest.json")
    if any(checksum(ROOT/k)!=v for k,v in files.items()):
        raise ValueError("changed writer output")
    save(REPORTS/"manifest.json",files)
    for budget in BUDGETS:
        archive = read(ROOT/f"archive{budget}.json")
        pred = read(ROOT/f"picks{budget}.json")
        report = evaluate({k:[row[:5] for row in rows] for k,rows in pred.items()},archive["stores"])
        report["comparisons"] = {a+"-"+b:compare(report["folds"],a,b)
                                 for a,bs in (("A",("positive","shapley","sampled")),
                                              ("C",("add","direct","batch","shuffle"))) for b in bs}
        report["resources"] = {name:[dict(peak=r["peak"],final=r["final"],boundaries=len(r["sizes"]))
                                     for r in log] for name,log in archive["usage"].items()}
        report.update(teachers=archive["teachers"],background=archive["background"])
        save(REPORTS/f"dense{budget}.json",report)
    meta = read(ROOT/"encoder.json")
    if (checksum(ROOT/"reranked.json")!=meta["digest"] or
            files["shortlist.json"]!=meta["shortlist_digest"]):
        raise ValueError("changed reranking")
    reranked = read(ROOT/"reranked.json")
    initial = read(ROOT/"shortlist.json")
    for key,rows in reranked.items():
        for a,b in zip(rows,initial[key],strict=True):
            if not set(a).issubset(b):
                raise ValueError("unseen record")
    stores = read(ROOT/f"archive{PRIMARY}.json")["stores"]
    report = evaluate(reranked,{k:stores[k] for k in reranked})
    save(REPORTS/"second.json",dict(encoding=meta,**report))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["freeze","grade"])
    args=parser.parse_args()
    (freeze if args.phase=="freeze" else grade)()
