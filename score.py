"""Replay without mutating checkpoints or reading any label to rank candidates."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from data import PRIMARY, REFERENCE, M3, SEEDS, load, index_for, missing_docs
from encode import embeddings, file_for
from history import apply, stream, replay_summary, IncrementalBM25
from observe import FIXED, HEADS, inputs
from network import predict, parameters
from sources import BASE, digest

PANEL = BASE/"evaluation"
TRAINED = BASE/"trained"
STAGES = ("zero","one","four","noise")
METHODS = ("bm25",*FIXED,*HEADS)
TESTS = (*PRIMARY,*REFERENCE)


def read(path):
    return json.loads(path.read_bytes())


def write(path,payload):
    with path.open("x",encoding="utf8") as out:
        json.dump(payload,out,allow_nan=False,indent=2,ensure_ascii=False)


def registration():
    files = read(TRAINED/"complete.json")
    for name, expected in files.items():
        if digest(TRAINED/name)!=expected:
            raise ValueError("model changed: "+name)
    for path,expected in read(TRAINED/"lock.json")["sources"].items():
        if digest(BASE/path)!=expected:
            raise ValueError("training code changed: "+path)
    return dict(sources={name:digest(BASE/name) for name in
                ("score.py","metrics.py","trained/complete.json","PROTOCOL.md")},
                descriptors={name:load(name).describe() for name in TESTS},
                vectors={name:digest(file_for(name)) for name in TESTS},
                old={name:digest(M3/"transfer/replay"/(name+".npz")) for name in REFERENCE},
                stages=list(STAGES),methods=list(METHODS))


def rankings(chosen,queries,index,emb,owners,weights):
    raw,valid,results = inputs(chosen,queries,index,emb)
    for name in HEADS:
        results[name] = np.concatenate([predict(raw[start:start+48],valid,weights[name],name)
                                        for start in range(0,len(queries),48)])
    bm = IncrementalBM25(chosen)
    results["bm25"] = np.stack([bm.score(query) for query in queries])
    order,margins = [],[]
    for name in METHODS:
        scores = results[name]
        if not np.isfinite(scores).all():
            raise ValueError("non-finite response")
        selected = np.argsort(-scores,axis=1,kind="stable")[:,:4]
        picked = np.take_along_axis(scores,selected,axis=1)
        order.append(np.where(picked>0,owners[selected],-1) if name=="bm25" else owners[selected])
        margins.append(picked[:,0]-picked[:,1])
    return np.stack(order).astype("int16"),np.stack(margins).astype("f")


def evaluate(name,run):
    if run is not None:
        expected = read(run/"lock.json")
        if expected!=registration():
            raise ValueError("locked input changed")
    dataset = load(name)
    missing,unseen_groups = missing_docs() if name=="doc" else ([],np.zeros(0,dtype="i"))
    queries = [*dataset.queries,*missing]
    lookup = index_for(dataset)
    lookup.update({item:offset+len(lookup) for offset,item in enumerate(missing)})
    vectors = embeddings(dataset)
    if len(lookup)!=len(vectors):
        raise ValueError("embedding alignment")
    events = []
    all_ranks,all_gap = [],[]
    for slot,seed in enumerate(SEEDS):
        started = time.perf_counter()
        weights = {key:parameters(TRAINED/f"readers-{seed}.npz",key) for key in HEADS}
        selected, owners = dataset.history(seed)
        log = stream(selected,seed)
        actions = replay_summary(selected,log)
        phases,scores = [],[]
        for stage in STAGES:
            rounds = {"zero":0,"one":1,"four":4,"noise":4}[stage]
            active = apply(selected,log,rounds,.2 if stage=="noise" else 0.,seed)
            ranks,margin = rankings(active,queries,lookup,vectors,owners,weights)
            phases.append(ranks)
            scores.append(margin)
        if name in REFERENCE:
            with np.load(M3/"transfer/replay"/(name+".npz"),allow_pickle=False) as prior:
                np.testing.assert_array_equal(prior["truth"],dataset.truth)
                np.testing.assert_array_equal(prior["corrections"][slot],actions["writes"])
                np.testing.assert_array_equal(prior["ranks"][:3,0,slot],np.stack(phases)[:3,0])
        all_ranks.append(np.stack(phases))
        all_gap.append(np.stack(scores))
        events.append(actions)
        print(name,seed,"writes",actions["writes"],"elapsed",round(time.perf_counter()-started,1),flush=True)
    raw = dict(ranks=np.stack(all_ranks,axis=2),gap=np.stack(all_gap,axis=2),
               classes=np.array(len(dataset.groups)),truth=dataset.truth,
               missing=unseen_groups,methods=np.array(METHODS),stages=np.array(STAGES))
    if run is not None:
        path = run/(name+".npz")
        with path.open("xb") as out:
            np.savez_compressed(out,**raw)
        write(run/(name+".json"),dict(dataset=dataset.describe(),missing=len(missing),
              missing_groups=len(set(unseen_groups)),history=events,digest=digest(path)))
    else:
        current = raw["ranks"][2,:,:,:,0]==dataset.truth
        initial = current[METHODS.index("initial")]
        for method,values in zip(METHODS,current,strict=True):
            print(method,"top1",round(100*values.mean(),2),"lost",round(100*(initial&~values).mean(),2))
    return raw


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=("dev","lock","external",*TESTS))
    parser.add_argument("--out",type=Path,default=PANEL)
    args = parser.parse_args()
    if args.task=="dev":
        evaluate("dev",None)
    elif args.task=="lock":
        frozen = registration()
        args.out.mkdir(exist_ok=False,parents=True)
        write(args.out/"lock.json",frozen)
    else:
        for key in (TESTS if args.task=="external" else (args.task,)):
            if (args.out/(key+".npz")).exists() or (args.out/(key+".json")).exists():
                raise FileExistsError("do not overwrite registered results")
            evaluate(key,args.out)
