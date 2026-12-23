"""Check first-seed online SQLite output against immutable multi-seed research traces."""
import argparse
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import numpy as np
import onnxruntime as ort
import tokenizers

from data import SEEDS
from history import stream, apply, trace_id
from retention.holdout import data_for
from selective.sets import load_panel
from sources import BASE, digest
from studio.engine import Models, LocalBook, MODES, phrase


def sentence(key):
    text = " ".join(key)
    if phrase(text) != key:
        raise ValueError("token round trip drift")
    return text


def example(name, folder, models, count):
    if name in ("multi", "risa"):
        dataset = data_for(name)[0].dataset
        lookup = BASE/"retention"/"evaluation"
    else:
        dataset = load_panel(name).dataset
        lookup = BASE/"selective"/"evaluation"
    path = lookup/(name+".npz")
    registered = json.loads(path.with_suffix(".json").read_bytes())
    if digest(path) != registered["sha256"] or dataset.signature() != registered["dataset"]["signature"]:
        raise ValueError("trace changed")
    with np.load(path, allow_pickle=False) as saved:
        index = list(saved["stages"]).index("four")
        ranks = saved["ranks"][index, :, 0]
        methods = list(saved["methods"])
    seed = SEEDS[0]
    selected, owners = dataset.history(seed)
    groups = apply(selected, stream(selected, seed), 4)
    if trace_id(groups) != registered["history"][0]["stages"]["four"]["snapshot"]:
        raise ValueError("different bank")
    database = folder/(name+".sqlite")
    with LocalBook(database, name, models) as book:
        book.set_language("zh" if name in ("cross", "risa") else "en")
        with book.db:
            book.db.executemany("INSERT INTO book_entry(project,uid,session,pointer,anchor) VALUES(?,?,?,?,?)",
                     [(name, str(owner), "episode", "ref", sentence(group[0]))
                      for owner, group in zip(owners, groups, strict=True)])
            book.db.executemany("INSERT INTO book_judgment VALUES(?,?,?,?)",
                    [(name, str(owner), sentence(key), "有用") for owner, group in zip(owners, groups, strict=True)
                     for key in group[1:]])
    indices = np.linspace(0, len(dataset.queries)-1, num=count, dtype="i")
    tests = [arm for arm in MODES if arm in methods]
    summary = {}
    with LocalBook(database, name, models) as book:
        for arm in tests:
            comparisons, times = [], []
            for query in indices:
                start = perf_counter()
                rows = book.find(sentence(dataset.queries[query]), mode=arm)
                times.append((perf_counter()-start)*1000)
                actual = [int(row["uid"]) for row in rows]
                expected = ranks[methods.index(arm), query]
                comparisons.append([*actual, *([-1]*(4-len(actual)))] == expected.tolist())
            summary[arm] = dict(count=count, same=sum(comparisons), first_ms=round(times[0], 2),
                                median_warm_ms=round(float(np.median(times[1:])), 2),
                                p95_warm_ms=round(float(np.percentile(times[1:], 95)), 2))
    return dict(catalog=len(groups), keys=sum(map(len, groups)), sample=indices.tolist(),
                methods=summary, trace=digest(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path)
    parser.add_argument("--count", type=int, default=40)
    options = parser.parse_args()
    result = dict(python=platform.python_version(), numpy=np.__version__, ort=ort.__version__,
                  tokenizers=tokenizers.__version__, seed=1823, domains={})
    with tempfile.TemporaryDirectory() as temporary:
        models = Models()
        for name in ("stack", "squad", "cross", "multi", "risa"):
            row = example(name, Path(temporary), models, options.count)
            result["domains"][name] = row
            print(name, "same", {arm: check["same"] for arm, check in row["methods"].items()}, flush=True)
    rows = [stats for domain in result["domains"].values() for stats in domain["methods"].values()]
    result["count"] = sum(row["count"] for row in rows)
    result["same"] = sum(row["same"] for row in rows)
    if options.save:
        with options.save.open("x", encoding="utf8") as out:
            json.dump(result, out, indent=2, allow_nan=False)
    if result["count"] != result["same"]:
        raise ValueError("ranking mismatch")
    print("identical top-4", result["count"])


if __name__ == "__main__":
    main()
