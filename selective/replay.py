"""Frozen, read-only, full-catalog comparisons. Observations do not take query labels."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from data import SEEDS, index_for
from history import stream, apply, replay_summary, trace_id
from selective.public import FILES, STORE
from selective.reader import (ARMS, HERE, MIX, RUN, Judge, Memory, first_reader, frozen,
                              promote, rank, read_json)
from selective.sets import LANG, load_panel, path_for, vectors
from sources import BASE, digest

PANEL = HERE/"evaluation"
STAGES = ("one", "four", "noise", "all")
FIXED = ("initial", "equal", "bm25", "dense", "word", "gap",
         *(f"mix{percent}" for percent in MIX if 0 < percent < 100))
METHODS = (*FIXED, "plain", "guard", *ARMS)
EVIDENCE = (*ARMS, "gap", "new_gap", "old_gap")
PRIMARY = tuple(LANG)


def write(path, data):
    with path.open("x", encoding="utf8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)


def verify_models():
    for folder in (RUN, BASE/"trained"):
        for file in read_json(folder/"complete.json"):
            frozen(folder, file)
        for name, expected in read_json(folder/"lock.json")["sources"].items():
            if digest(folder.parent/name) != expected:
                raise ValueError("source drift: "+name)


def register():
    verify_models()
    descriptions = {}
    for name in PRIMARY:
        panel = load_panel(name)
        descriptions[name] = panel.describe()
        vectors(panel.dataset)
    files = ("replay.py", "metrics.py", "PROTOCOL.md", "reader.py", "sets.py", "public.py",
             "trained/complete.json", "../trained/complete.json", "../metrics.py")
    return dict(sources={name: digest(HERE/name) for name in files},
                descriptors=descriptions, vectors={name: digest(path_for(name)) for name in PRIMARY},
                public={name: digest(STORE/name) for name in FILES}, seeds=list(SEEDS),
                stages=list(STAGES), methods=list(METHODS), evidence=list(EVIDENCE),
                mix=read_json(RUN/"dev.json")["selected"])


def active_history(selected, log, stage, seed):
    if stage == "all":
        return selected
    return apply(selected, log, 1 if stage == "one" else 4, .2 if stage == "noise" else 0., seed)


def rank_batch(memory, queries, matrix, heads, judges):
    batch = memory.compare(queries, matrix)
    fields = batch.features()
    initial, equal = rank(batch.old.equal), rank(batch.new.equal)
    rows = {"initial": initial, "equal": equal, "dense": rank(batch.new.dense), "word": rank(batch.new.word)}
    for percent in MIX:
        if 0 < percent < 100:
            rows[f"mix{percent}"] = rank(batch.mixed(percent))
    rows["bm25"] = np.stack([memory.bm.top(key) for key in queries])
    for name, weights in heads.items():
        rows[name] = rank(batch.plain(weights))
    old = initial[:, 0]
    gap = batch.old_gap - batch.new_gap
    evidence = dict(gap=gap, old_gap=batch.old_gap, new_gap=batch.new_gap)
    rows["gap"] = promote(equal, old, gap > 0)
    for name, model in judges.items():
        odds = batch.odds(fields, model)
        evidence[name] = odds
        rows[name] = promote(equal, old, odds + math.log(1.5) > 0)
    return np.stack([rows[name] for name in METHODS]), np.stack([evidence[name] for name in EVIDENCE])


def replay(groups, queries, owners, lookup, matrix, heads, judges):
    values = matrix[[lookup[item] for group in groups for item in group]]
    memory = Memory(groups, values)
    block = min(1024, max(32, 340000//len(values)))
    orders, evidence = [], []
    for offset in range(0, len(queries), block):
        items = queries[offset:offset+block]
        values_q = matrix[[lookup[query] for query in items]]
        picks, scores = rank_batch(memory, items, values_q, heads, judges)
        if not np.isfinite(scores).all():
            raise ValueError("bad evidence")
        orders.append(np.where(picks < 0, -1, owners[picks]).astype("int16"))
        evidence.append(scores)
    return np.concatenate(orders, axis=1), np.concatenate(evidence, axis=1)


def evaluate(name, folder):
    panel = load_panel(name)
    data = panel.dataset
    matrix = vectors(data)
    lookup = index_for(data)
    orders, numbers, logs = [], [], []
    if len(data.groups) > 32767:
        raise ValueError("address count")
    for seed in SEEDS:
        started = time.perf_counter()
        heads = {tag: first_reader(tag, seed) for tag in ("plain", "guard")}
        judges = {arm: Judge.load(seed, arm) for arm in ARMS}
        selected, owners = data.history(seed)
        actions = stream(selected, seed)
        log = replay_summary(selected, actions)
        log.update(stages={}, owners=trace_id(owners.tolist()))
        rankings, scores = [], []
        for stage in STAGES:
            active = active_history(selected, actions, stage, seed)
            ranks, values = replay(active, data.queries, owners, lookup, matrix, heads, judges)
            log["stages"][stage] = dict(snapshot=trace_id(active), keys=sum(map(len, active)))
            rankings.append(ranks)
            scores.append(values)
        orders.append(np.stack(rankings))
        numbers.append(np.stack(scores))
        logs.append(log)
        print(name, seed, log["writes"], round(time.perf_counter()-started, 1), flush=True)
    file = folder/(name+".npz")
    with file.open("xb") as out:
        np.savez_compressed(out, ranks=np.stack(orders, axis=2), proof=np.stack(numbers, axis=2),
                            truth=data.truth, clusters=panel.clusters, methods=np.array(METHODS),
                            stages=np.array(STAGES), seeds=np.array(SEEDS), evidence=np.array(EVIDENCE))
    write(file.with_suffix(".json"), dict(dataset=panel.describe(), history=logs, sha256=digest(file)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("lock", "external", *PRIMARY))
    parser.add_argument("--out", type=Path, default=PANEL)
    args = parser.parse_args()
    current = register()
    if args.task == "lock":
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out/"lock.json", current)
        print("locked", digest(args.out/"lock.json"), flush=True)
    else:
        if current != read_json(args.out/"lock.json"):
            raise ValueError("frozen experiment changed")
        for domain in (PRIMARY if args.task == "external" else (args.task,)):
            if any((args.out/(domain+ext)).exists() for ext in (".json", ".npz")):
                raise FileExistsError("refuse to overwrite results")
            evaluate(domain, args.out)
