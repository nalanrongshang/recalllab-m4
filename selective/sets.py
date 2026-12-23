"""Build three source-location tasks without exporting text or evaluation dependences."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import time

import numpy as np

from data import Episodes, distinct, text_key
from encode import Encoder, PINS
from history import trace_id
from sources import digest
from selective.public import STORE, read, dialogs

LANG = {"stack": "en", "squad": "en", "cross": "zh"}


@dataclass
class Panel:
    dataset: Episodes
    clusters: np.ndarray

    def describe(self):
        return dict(**self.dataset.describe(), clusters=len(set(self.clusters)),
                    cluster_id=trace_id(self.clusters.tolist()))


def build(name, history, tests):
    blocked = distinct("clinc")[1]
    removed = Counter(history_rows=len(history), test_rows=len(tests))
    known = defaultdict(set)
    for key, label in history:
        if key and key not in blocked:
            known[key].add(label)
        else:
            removed["excluded_history"] += 1
    entries = defaultdict(list)
    for key, labels in known.items():
        if len(labels) == 1:
            entries[next(iter(labels))].append(key)
        else:
            removed["conflicting_history_keys"] += 1
    lookup = {label: position for position, label in enumerate(sorted(entries))}
    labels = defaultdict(set)
    for key, target, cluster in tests:
        labels[key].add(target)
    queries = {}
    groups = {}
    for key, target, cluster in tests:
        if not key or key in blocked:
            removed["empty_or_fit"] += 1
        elif key in known:
            removed["in_history"] += 1
        elif len(labels[key]) != 1:
            removed["ambiguous_test"] += 1
        elif key in queries:
            removed["duplicate"] += 1
        elif target not in lookup:
            removed["unknown"] += 1
        else:
            queries[key] = (lookup[target], groups.setdefault(cluster, len(groups)))
    truth, clusters = np.asarray(list(queries.values()), dtype="i").T
    dataset = Episodes(name, [entries[label] for label in lookup], list(queries), truth, dict(removed))
    dataset.describe()
    return Panel(dataset, clusters)


def stack():
    text = read("stack.txt").decode("utf8").splitlines()
    labels = list(map(int, read("topics.txt").decode("utf8").splitlines()))
    if len(text) != 16407 or set(labels) != set(range(1, 21)):
        raise ValueError("wrong release")
    keys = defaultdict(set)
    for query, topic in zip(text, labels, strict=True):
        keys[text_key(query)].add(topic)
    groups = defaultdict(list)
    for key, values in keys.items():
        if key and len(values) == 1:
            groups[next(iter(values))].append(key)
    history, tests = [], []
    generator = np.random.default_rng(17911)
    for label, items in sorted(groups.items()):
        order = generator.permutation(len(items))
        history.extend((items[index], label) for index in order[:100])
        tests.extend((items[index], label, label) for index in order[100:])
    panel = build("stack", history, tests)
    panel.dataset.removed["raw_total"] = len(text)
    panel.dataset.removed["pre_split_removed"] = len(text) - len(history) - len(tests)
    return panel


def squad():
    articles = json.loads(read("squad.json"))["data"]
    history, tests = [], []
    sources = set()
    for article, item in enumerate(articles):
        for position, part in enumerate(item["paragraphs"]):
            if part["context"] in sources:
                raise ValueError("repeated passage")
            sources.add(part["context"])
            label = (article, position)
            items = [text_key(record["question"]) for record in part["qas"]]
            if len(items) >= 2:
                tests.append((items.pop(), label, article))
            history.extend((query, label) for query in items)
    return build("squad", history, tests)


def cross_rows(part):
    source = dialogs(part)
    rows = []
    for session, record in source.items():
        for turn in record["messages"]:
            if turn["role"] != "usr":
                continue
            action = tuple(sorted({tuple(item[:3]) for item in turn["dialog_act"] if item[0] != "General"}))
            if action:
                rows.append((text_key(turn["content"]), action, session))
    return rows, set(source)


def cross():
    history, prior = cross_rows("train")
    tests, current = cross_rows("test")
    if prior & current:
        raise ValueError("shared conversation")
    return build("cross", [(key, label) for key, label, _ in history], tests)


def load_panel(name):
    return {"stack": stack, "squad": squad, "cross": cross}[name]()


def path_for(name):
    return STORE/("single-"+name+".npz")


def vectors(dataset):
    path = path_for(dataset.name)
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    if metadata["sha256"] != digest(path) or metadata["signature"] != dataset.signature():
        raise ValueError("vector drift")
    if metadata["encoder"] != list(PINS[LANG[dataset.name]]) or metadata["batch"] != 1:
        raise ValueError("wrong encoder")
    with np.load(path, allow_pickle=False) as stored:
        result = stored["vectors"]
    if len(result) != len(dataset.bank) or not np.isfinite(result).all():
        raise ValueError("incomplete vector cache")
    return result


def encode(panel):
    import onnxruntime as ort
    import tokenizers
    dataset = panel.dataset
    name = dataset.name
    path = path_for(name)
    if path.exists():
        print(name, vectors(dataset).shape, "cached", flush=True)
        return
    start = time.perf_counter()
    model = Encoder(LANG[name])
    keys = dataset.bank
    data = model(keys)
    np.testing.assert_array_equal(data[::327], model(keys[::327]))
    with path.open("xb") as out:
        np.savez_compressed(out, vectors=data)
    meta = dict(signature=dataset.signature(), encoder=PINS[LANG[name]], shape=data.shape, batch=1,
                sha256=digest(path), seconds=time.perf_counter()-start, ort=ort.__version__,
                tokenizers=tokenizers.__version__, numpy=np.__version__)
    with path.with_suffix(".json").open("x", encoding="utf8") as out:
        json.dump(meta, out, indent=2, allow_nan=False)
    print(name, data.shape, round(meta["seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encode", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    for source in args.names or LANG:
        result = load_panel(source)
        print(result.describe(), flush=True)
        if args.encode:
            encode(result)
