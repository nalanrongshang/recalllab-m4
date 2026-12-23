"""Shared-history evaluation of a shortlist model and full-catalog controls."""
import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from adaptive.public import FILES, STORE
from adaptive.reader import ARMS, HERE, RUN, Reranker, evidence, rerank
from adaptive.sets import LANG, file_for, panel, load_vectors
from data import SEEDS, index_for
from history import stream, replay_summary, trace_id
from selective.reader import (Judge, Memory, first_reader, frozen, promote, rank, read_json)
from selective.replay import active_history, verify_models, write
from selective.sets import load_panel, path_for, vectors
from sources import digest

PANEL = HERE/"evaluation"
PRIMARY = tuple(LANG)
KNOWN = ("stack", "squad")
METHODS = ("initial", "equal", "bm25", "dense", "word", "count", "fixed", "fixed64", "plain", "guard", "gate", *ARMS)
STAGES = ("four", "noise", "all")


def input_data(name):
    if name in KNOWN:
        result = load_panel(name)
        return result, index_for(result.dataset), vectors(result.dataset)
    result = panel(name)
    lookup, matrix = load_vectors(result.dataset)
    return result, lookup, matrix


def register():
    verify_models()
    for file in read_json(RUN/"complete.json"):
        frozen(RUN, file)
    settings = read_json(RUN/"lock.json")
    for name, expected in settings["sources"].items():
        if digest(HERE/name) != expected:
            raise ValueError("training input changed: "+name)
    names = (*PRIMARY, *KNOWN)
    sources = ("replay.py", "metrics.py", "public.py", "sets.py", "reader.py", "PROTOCOL.md", "trained/complete.json",
               "../selective/replay.py", "../selective/reader.py", "../selective/trained/complete.json",
               "../selective/evaluation/lock.json", "../trained/complete.json", "../metrics.py")
    return dict(sources={name: digest(HERE/name) for name in sources},
                panels={name: input_data(name)[0].describe() for name in names},
                public={name: digest(STORE/name) for name in FILES},
                vectors={name: digest(path_for(name) if name in KNOWN else file_for(name)) for name in names},
                seeds=list(SEEDS), stages=list(STAGES), methods=list(METHODS), known=list(KNOWN),
                weight=settings["data"]["dev"]["selected"])


def models(seed):
    return ({tag: first_reader(tag, seed) for tag in ("plain", "guard")},
            Judge.load(seed), {arm: Reranker.load(seed, arm) for arm in ARMS})


def compare(memory, questions, matrix, bundle, weight):
    heads, gate, learners = bundle
    batch = memory.compare(questions, matrix)
    selected, values = evidence(batch)
    old, equal = rank(batch.old.equal), selected[:, :4]
    support = np.log(memory.now.sizes.astype("f"))
    adjusted = batch.new.equal+weight*support
    rows = dict(initial=old, equal=equal, bm25=np.stack([memory.bm.top(query) for query in questions]),
                dense=rank(batch.new.dense), word=rank(batch.new.word),
                count=np.broadcast_to(rank(support[None])[0], equal.shape),
                fixed=rank(adjusted), fixed64=rerank(selected, np.take_along_axis(adjusted, selected, axis=1)))
    for name, weights in heads.items():
        rows[name] = rank(batch.plain(weights))
    decision = batch.odds(batch.features(), gate)
    rows["gate"] = promote(equal, old[:, 0], decision+math.log(1.5) > 0)
    for arm, learner in learners.items():
        scores = learner(values)
        if not np.isfinite(scores).all():
            raise ValueError("invalid learned scores")
        rows[arm] = rerank(selected, scores)
    return np.stack([rows[name] for name in METHODS]), selected


def replay(active, questions, owners, lookup, matrix, bundle, weight):
    memory = Memory(active, matrix[[lookup[key] for group in active for key in group]])
    block = min(1024, max(32, 340000//len(memory.now.owner)))
    rankings, candidates = [], []
    for start in range(0, len(questions), block):
        queries = questions[start:start+block]
        ranks, selected = compare(memory, queries, matrix[[lookup[key] for key in queries]], bundle, weight)
        rankings.append(np.where(ranks >= 0, owners[ranks], -1).astype("int16"))
        candidates.append(owners[selected].astype("int16"))
    counts = memory.now.sizes[np.argsort(owners)]
    return np.concatenate(rankings, axis=1), np.concatenate(candidates), counts


def evaluate(name, folder, registry):
    episode, lookup, matrix = input_data(name)
    data = episode.dataset
    if len(data.groups) > 32767:
        raise ValueError("address overflow")
    stages = STAGES[:1] if name in KNOWN else STAGES
    records, snapshots, support, history = [], [], [], []
    for seed in SEEDS:
        started = perf_counter()
        bundle = models(seed)
        selected, owners = data.history(seed)
        actions = stream(selected, seed)
        summary = replay_summary(selected, actions)
        summary.update(stages={}, owners=trace_id(owners.tolist()))
        rankings, candidates, counts = [], [], []
        for stage in stages:
            active = active_history(selected, actions, stage, seed)
            order, shortlist, sizes = replay(active, data.queries, owners, lookup, matrix, bundle, registry["weight"])
            summary["stages"][stage] = dict(snapshot=trace_id(active), keys=int(sizes.sum()))
            rankings.append(order)
            candidates.append(shortlist)
            counts.append(sizes)
        records.append(np.stack(rankings))
        snapshots.append(np.stack(candidates))
        support.append(np.stack(counts))
        history.append(summary)
        print(name, seed, summary["writes"], round(perf_counter()-started, 2), flush=True)
    raw = dict(ranks=np.stack(records, axis=2), candidates=np.stack(snapshots, axis=1),
               support=np.stack(support, axis=1), truth=data.truth, clusters=episode.clusters,
               seeds=np.array(SEEDS), stages=np.array(stages), methods=np.array(METHODS))
    if name in KNOWN:
        previous = HERE/"../selective/evaluation"/(name+".npz")
        if digest(previous) != read_json(previous.with_suffix(".json"))["sha256"]:
            raise ValueError("previous ranking drift")
        with np.load(previous, allow_pickle=False) as reference:
            np.testing.assert_array_equal(reference["truth"], raw["truth"])
            for index, arm in enumerate(METHODS):
                if arm in reference["methods"]:
                    prior = reference["ranks"][1, list(reference["methods"]).index(arm)]
                    np.testing.assert_array_equal(raw["ranks"][0, index], prior)
    path = folder/(name+".npz")
    with path.open("xb") as out:
        np.savez_compressed(out, **raw)
    write(path.with_suffix(".json"), dict(history=history, dataset=episode.describe(), sha256=digest(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("lock", "external", *PRIMARY, *KNOWN))
    parser.add_argument("--out", type=Path, default=PANEL)
    args = parser.parse_args()
    registration = register()
    if args.task == "lock":
        args.out.mkdir(exist_ok=False, parents=True)
        write(args.out/"lock.json", registration)
        print("locked", digest(args.out/"lock.json"), flush=True)
    else:
        if registration != read_json(args.out/"lock.json"):
            raise ValueError("registered inputs changed")
        for source in ((*KNOWN, *PRIMARY) if args.task == "external" else (args.task,)):
            if any((args.out/(source+extension)).exists() for extension in (".json", ".npz")):
                raise FileExistsError("not overwriting first scores")
            evaluate(source, args.out, registration)
