"""Reserved-session ranking with identical materialized prior histories."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from adaptive.reader import Reranker, evidence, rerank
from adaptive.replay import PANEL as PREVIOUS, PRIMARY, STAGES
from adaptive.sets import file_for
from data import SEEDS
from history import stream, trace_id, replay_summary
from retention.holdout import path_for, data_for
from retention.reader import HERE, RUN, model, pin
from retention.selection import choose, verify, DEV
from selective.reader import Memory, frozen, read_json, rank
from selective.replay import active_history, write
from sources import digest

PANEL = HERE/"evaluation"
HEADS = ("adaptive", "affine", "balanced", "retention")
METHODS = ("initial", "equal", "bm25", "fixed", "fixed64", *HEADS,
           *(f"{policy}_{arm}" for policy in ("pin", "tail") for arm in HEADS))


def register():
    verify(RUN)
    for file in read_json(RUN/"complete.json"):
        frozen(RUN, file)
    selected = read_json(RUN/"selection.json")
    if selected != choose(DEV):
        raise ValueError("selection drift")
    files = ("replay.py", "metrics.py", "holdout.py", "selection.py", "PROTOCOL.md", "trained/complete.json",
             "../adaptive/replay.py", "../adaptive/metrics.py", "../adaptive/sets.py", "../adaptive/reader.py",
             "../adaptive/evaluation/lock.json", "../adaptive/trained/complete.json",
             "../selective/reader.py", "../selective/replay.py")
    return dict(sources={path: digest(HERE/path) for path in files}, weight=selected["weight"],
                selected=selected["passed"], controls=read_json(PREVIOUS/"lock.json")["weight"],
                inputs={name: [digest(file_for(name)), digest(path_for(name)), digest(PREVIOUS/(name+".json"))]
                        for name in PRIMARY}, methods=list(METHODS), seeds=list(SEEDS), stages=list(STAGES))


def compare(memory, queries, vectors, readers, weight):
    batch = memory.compare(queries, vectors)
    options, inputs = evidence(batch)
    current = options[:, :4]
    support = memory.now.sizes
    adjusted = batch.new.equal+weight*np.log(support.astype("f"))
    results = dict(initial=rank(batch.old.equal), equal=current,
                   bm25=np.stack([memory.bm.top(key) for key in queries]),
                   fixed=rank(adjusted), fixed64=rerank(options, np.take_along_axis(adjusted, options, axis=1)))
    for arm, head in readers.items():
        predicted = head(inputs)
        if not np.isfinite(predicted).all():
            raise ValueError("non-finite scores")
        order = rerank(options, predicted)
        results[arm] = order
        results["pin_"+arm] = pin(current, order, support)
        results["tail_"+arm] = pin(current, order, support, tail=True)
    return np.stack([results[tag] for tag in METHODS]), options


def evaluate(name, folder, lock):
    episode, lookup, matrix = data_for(name)
    data = episode.dataset
    history = read_json(PREVIOUS/(name+".json"))["history"]
    recordings, candidates, support = [], [], []
    for index, seed in enumerate(SEEDS):
        started = perf_counter()
        selected, owners = data.history(seed)
        actions = stream(selected, seed)
        log = replay_summary(selected, actions)
        if any(history[index][key] != value for key, value in log.items()):
            raise ValueError("different teaching stream")
        readers = {tag: Reranker.load(seed, tag) for tag in HEADS[:-1]}
        readers["retention"] = model(seed)
        states, lists, sizes = [], [], []
        for stage in STAGES:
            groups = active_history(selected, actions, stage, seed)
            if trace_id(groups) != history[index]["stages"][stage]["snapshot"]:
                raise ValueError("memory drift")
            bank = Memory(groups, matrix[[lookup[key] for group in groups for key in group]])
            chunks, ids = [], []
            for offset in range(0, len(data.queries), 96):
                items = data.queries[offset:offset+96]
                order, choices = compare(bank, items, matrix[[lookup[key] for key in items]], readers, lock["controls"])
                chunks.append(np.where(order < 0, -1, owners[order]).astype("int16"))
                ids.append(owners[choices].astype("int16"))
            states.append(np.concatenate(chunks, axis=1))
            lists.append(np.concatenate(ids))
            sizes.append(bank.now.sizes[np.argsort(owners)])
        recordings.append(np.stack(states))
        candidates.append(np.stack(lists))
        support.append(np.stack(sizes))
        print(name, seed, len(data.queries), round(perf_counter()-started, 1), flush=True)
    destination = folder/(name+".npz")
    with destination.open("xb") as out:
        np.savez_compressed(out, ranks=np.stack(recordings, axis=2), candidates=np.stack(candidates, axis=1),
                            support=np.stack(support, axis=1), truth=data.truth, clusters=episode.clusters,
                            stages=np.array(STAGES), seeds=np.array(SEEDS), methods=np.array(METHODS))
    write(destination.with_suffix(".json"), dict(dataset=episode.describe(), history=history,
          sha256=digest(destination)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("lock", "external", *PRIMARY))
    parser.add_argument("--out", type=Path, default=PANEL)
    args = parser.parse_args()
    registry = register()
    if args.task == "lock":
        args.out.mkdir(exist_ok=False, parents=True)
        write(args.out/"lock.json", registry)
        print("locked", digest(args.out/"lock.json"))
    else:
        if registry != read_json(args.out/"lock.json"):
            raise ValueError("registration drift")
        for domain in PRIMARY if args.task == "external" else (args.task,):
            if any((args.out/(domain+suffix)).exists() for suffix in (".json", ".npz")):
                raise FileExistsError("cannot overwrite reserved data")
            evaluate(domain, args.out, registry)
