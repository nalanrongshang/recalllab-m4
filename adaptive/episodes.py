"""Training-only extraction. Only disjoint source/query episodes enter model fitting."""
from collections import defaultdict
import hashlib
import json
import time

import numpy as np

from adaptive.public import STORE
from adaptive.reader import LAMBDA, HERE, evidence
from data import index_for, load
from encode import embeddings, file_for
from history import stream, apply, trace_id
from selective.public import STORE as ARCHIVES
from selective.reader import Memory, read_json
from selective.replay import write
from selective.sets import cross_rows, load_panel, vectors, path_for
from sources import digest

CACHE = STORE/"episodes.npz"


def source_lock():
    return dict(sources={path: digest(HERE/path) for path in
                ("PROTOCOL.md", "reader.py", "episodes.py", "../selective/reader.py", "../selective/sets.py",
                 "../selective/trained/complete.json", "../trained/complete.json", "../history.py")},
                vectors=[digest(file_for("fit")), digest(path_for("cross"))],
                cross_file=digest(ARCHIVES/"train.zip"))


def split_number(session):
    return int(hashlib.sha256(session.encode()).hexdigest(), 16) % 10


def cross_episodes():
    dataset = load_panel("cross").dataset
    lookup, matrix = index_for(dataset), vectors(dataset)
    shards = {}
    for key, _, session in cross_rows("train")[0]:
        shards.setdefault(key, split_number(session))
    for held in range(10):
        groups, questions, targets = [], [], []
        for group in dataset.groups:
            bank = [key for key in group if shards[key] < 9 and shards[key] != held]
            if bank:
                for key in group:
                    if shards[key] == held:
                        questions.append(key)
                        targets.append(len(groups))
                groups.append(bank)
        seed = 51113+held
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(groups))
        support = [[groups[owner][index] for index in rng.permutation(len(groups[owner]))[:5]] for owner in order]
        yield f"cross-{held}", seed, support, questions, np.argsort(order)[targets], lookup, matrix


def clinc_episodes():
    dataset = load("fit")
    lookup, matrix = index_for(dataset), embeddings(dataset)
    for episode in range(9):
        seed = 64121+episode
        rng = np.random.default_rng(seed)
        support, questions, targets = [], [], []
        for position, owner in enumerate(rng.permutation(len(dataset.groups))):
            group = dataset.groups[owner]
            order = rng.permutation(len(group))
            support.append([group[index] for index in order[:5]])
            questions.extend(group[index] for index in order[5:21])
            targets.extend([position]*16)
        yield f"clinc-{episode}", seed, support, questions, np.array(targets), lookup, matrix


def generate(label, seed, support, questions, targets, lookup, matrix):
    if {item for group in support for item in group} & set(questions):
        raise ValueError("query also in support")
    active = apply(support, stream(support, seed), 4)
    book = Memory(active, matrix[[lookup[item] for group in active for item in group]])
    rows, candidates, totals = [], [], np.zeros(len(LAMBDA), dtype="i")
    for start in range(0, len(questions), 96):
        items = questions[start:start+96]
        batch = book.compare(items, matrix[[lookup[key] for key in items]])
        selected, values = evidence(batch)
        rows.append(values)
        candidates.append(selected)
        if label == "cross-9":
            for slot, weight in enumerate(LAMBDA):
                scores = batch.new.equal+weight*np.log(book.now.sizes.astype("f"))
                totals[slot] += (scores.argmax(1) == targets[start:start+96]).sum()
    arrays = np.concatenate(rows)
    choices = np.concatenate(candidates)
    correct = choices == targets[:, None]
    eligible = correct.any(axis=1)
    labels = targets[eligible]
    multiplier = 1./np.bincount(labels)[labels]
    multiplier /= multiplier.mean()
    notes = dict(name=label, entries=len(active), queries=len(questions), hits=int(eligible.sum()),
                 subjects=len(set(labels)), snapshot=trace_id(active), query_id=trace_id(questions))
    if label == "cross-9":
        notes.update(control_correct=totals.tolist(), weights=list(LAMBDA), selected=LAMBDA[int(totals.argmax())])
    return arrays[eligible], correct[eligible].argmax(axis=1).astype("i"), multiplier.astype("f"), notes


def main():
    start = time.perf_counter()
    lock = source_lock()
    if CACHE.exists():
        if read_json(CACHE.with_suffix(".json"))["source"] != lock:
            raise ValueError("training source drift")
        raise FileExistsError("training observations already present")
    train, labels, weights, summaries = [], [], [], []
    for generator in (cross_episodes, clinc_episodes):
        for example in generator():
            values, truth, importance, metadata = generate(*example)
            if metadata["name"] == "cross-9":
                validation = metadata
            else:
                train.append(values)
                labels.append(truth)
                weights.append(importance)
                summaries.append(metadata)
            print(metadata["name"], metadata["entries"], metadata["queries"], metadata["hits"],
                  round(time.perf_counter()-start, 1), flush=True)
    if source_lock() != lock:
        raise ValueError("training input changed")
    with CACHE.open("xb") as out:
        np.savez(out, features=np.concatenate(train), labels=np.concatenate(labels), weights=np.concatenate(weights))
    write(CACHE.with_suffix(".json"), dict(source=lock, sha256=digest(CACHE), train=summaries, dev=validation))
    print("development lambda", validation["selected"], flush=True)


if __name__ == "__main__":
    main()
