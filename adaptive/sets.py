"""Source-location tasks with untouched evaluation sessions and no label text in the reader."""
import argparse
import json
from time import perf_counter

import numpy as np

from adaptive.public import STORE, archive, checked
from data import SEEDS, text_key
from encode import Encoder, PINS
from history import trace_id
from selective.sets import build, cross_rows
from sources import digest

LANG = {"multi": "en", "risa": "zh"}


def risa():
    split = json.loads(checked("risa-split.json"))
    history, tests = [], []
    sessions = set()
    with archive("risa") as raw:
        for name, destination in (("all_train10000.json", history), ("all_test600_new.json", tests)):
            source = json.loads(raw.read("source-data/"+name))
            ids = {record["dialogue_id"] for record in source}
            if ids != set(split[name]) or sessions & ids or len(ids) != len(source):
                raise ValueError("inconsistent session split")
            sessions.update(ids)
            for record in source:
                for turn in record["dialogue"]:
                    label = tuple(sorted({tuple(act[:3]) for act in turn["user_actions"]
                                          if len(act) >= 3 and act[2] and act[2].strip()}))
                    if label:
                        destination.append((text_key(turn["user_utterance"]), label, record["dialogue_id"]))
    return history, tests


def multi():
    history, tests = [], []
    with archive("multi") as raw:
        test = set(raw.read("MultiWOZ_2.1/testListFile.txt").decode().splitlines())
        dev = set(raw.read("MultiWOZ_2.1/valListFile.txt").decode().splitlines())
        source = json.loads(raw.read("MultiWOZ_2.1/data.json"))
        if not (test and dev and test <= set(source) and dev <= set(source)) or test & dev:
            raise ValueError("invalid sessions")
        for uid, session in source.items():
            if uid in dev or any(bool(turn["metadata"]) != bool(index % 2)
                                 for index, turn in enumerate(session["log"])):
                continue
            for turn in session["log"][::2]:
                label = tuple(sorted({(act, slot) for act, pairs in (turn.get("dialog_act") or {}).items()
                                      if not act.lower().startswith("general-")
                                      for slot, _ in pairs if slot and slot.lower() != "none"}))
                if label:
                    destination = tests if uid in test else history
                    destination.append((text_key(turn["text"]), label, uid))
    return history, tests


def panel(name):
    history, tests = {"multi": multi, "risa": risa}[name]()
    blocked = {row[0] for row in cross_rows("train")[0]}
    bank = [(key, label) for key, label, _ in history if key not in blocked]
    cases = [row for row in tests if row[0] not in blocked]
    result = build(name, bank, cases)
    result.dataset.removed.update(history_cross_overlap=len(history)-len(bank), test_cross_overlap=len(tests)-len(cases))
    return result


def required(dataset):
    subset = set(dataset.queries)
    for seed in SEEDS:
        support, _ = dataset.history(seed)
        subset.update(item for group in support for item in group)
    return [item for item in dataset.bank if item in subset]


def file_for(name):
    return STORE/f"single-{name}.npz"


def load_vectors(dataset):
    source = file_for(dataset.name)
    meta = json.loads(source.with_suffix(".json").read_bytes())
    keys = required(dataset)
    if (meta["signature"] != dataset.signature() or meta["keys"] != trace_id(keys)
            or digest(source) != meta["sha256"] or meta["encoder"] != list(PINS[LANG[dataset.name]])):
        raise ValueError("wrong embeddings")
    with np.load(source, allow_pickle=False) as records:
        vectors = records["vectors"]
    if len(keys) != len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("incomplete embeddings")
    return {key: pos for pos, key in enumerate(keys)}, vectors


def encode(dataset):
    import onnxruntime as ort
    import tokenizers
    path = file_for(dataset.name)
    if path.exists():
        print("cached", load_vectors(dataset)[1].shape)
        return
    start = perf_counter()
    language = LANG[dataset.name]
    encoder = Encoder(language)
    keys = required(dataset)
    result = encoder(keys)
    np.testing.assert_array_equal(result[::211], encoder(keys[::211]))
    with path.open("xb") as file:
        np.savez_compressed(file, vectors=result)
    info = dict(signature=dataset.signature(), keys=trace_id(keys), sha256=digest(path), shape=result.shape,
                encoder=PINS[language], batch=1, ort=ort.__version__, tokenizers=tokenizers.__version__,
                numpy=np.__version__, seconds=perf_counter()-start)
    with path.with_suffix(".json").open("x", encoding="utf8") as out:
        json.dump(info, out, indent=2, allow_nan=False)
    print("encoded", dataset.name, result.shape, info["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--encode", action="store_true")
    args = parser.parse_args()
    for key in args.names or LANG:
        current = panel(key)
        print(current.describe(), flush=True)
        if args.encode:
            encode(current.dataset)
