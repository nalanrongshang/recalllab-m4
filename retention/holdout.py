"""New sessions within two known catalogs. Reuse all prior histories without alteration."""
import argparse
import json
from time import perf_counter
import numpy as np

from adaptive.public import archive, checked, STORE
from adaptive.sets import LANG, load_vectors, multi, risa
from data import text_key
from encode import Encoder, PINS
from history import trace_id
from selective.replay import write
from selective.sets import build, cross_rows
from sources import digest


def reserved_multi():
    result = []
    with archive("multi") as source:
        valid = set(source.read("MultiWOZ_2.1/valListFile.txt").decode().splitlines())
        test = set(source.read("MultiWOZ_2.1/testListFile.txt").decode().splitlines())
        records = json.loads(source.read("MultiWOZ_2.1/data.json"))
        if valid & test or not valid <= set(records):
            raise ValueError("split error")
        for uid, session in records.items():
            if uid not in valid or any(bool(turn["metadata"]) != bool(index % 2)
                                       for index, turn in enumerate(session["log"])):
                continue
            for turn in session["log"][::2]:
                label = tuple(sorted({(act, slot) for act, pairs in (turn.get("dialog_act") or {}).items()
                                      if not act.lower().startswith("general-")
                                      for slot, _ in pairs if slot and slot.lower() != "none"}))
                if label:
                    result.append((text_key(turn["text"]), label, uid))
    return result


def reserved_risa():
    result = []
    split = json.loads(checked("risa-split.json"))
    name = "all_dev600.json"
    with archive("risa") as source:
        records = json.loads(source.read("source-data/"+name))
    if set(split[name]) != {record["dialogue_id"] for record in records}:
        raise ValueError("split error")
    for record in records:
        for turn in record["dialogue"]:
            label = tuple(sorted({tuple(act[:3]) for act in turn["user_actions"]
                                  if len(act) >= 3 and act[2] and act[2].strip()}))
            if label:
                result.append((text_key(turn["user_utterance"]), label, record["dialogue_id"]))
    return result


def panels(name):
    source, prior = {"multi": multi, "risa": risa}[name]()
    reserved = {"multi": reserved_multi, "risa": reserved_risa}[name]()
    if {row[2] for row in reserved} & {row[2] for row in [*source, *prior]}:
        raise ValueError("existing conversation")
    blocked = {row[0] for row in cross_rows("train")[0]}
    bank = [(key, label) for key, label, _ in source if key not in blocked]
    cases = [row for row in prior if row[0] not in blocked]
    previous = build(name, bank, cases)
    previous.dataset.removed.update(history_cross_overlap=len(source)-len(bank), test_cross_overlap=len(prior)-len(cases))
    blocked.update(row[0] for row in prior)
    new = [row for row in reserved if row[0] not in blocked]
    result = build(name, bank, new)
    result.dataset.removed.update(raw_reserved=len(reserved), blocked_by_old_or_cross=len(reserved)-len(new))
    if result.dataset.groups != previous.dataset.groups or set(result.dataset.queries) & set(previous.dataset.bank):
        raise ValueError("changed memory or repeated query")
    return previous, result


def path_for(name):
    return STORE/("reserved-"+name+".npz")


def data_for(name):
    previous, current = panels(name)
    lookup, matrix = load_vectors(previous.dataset)
    file = path_for(name)
    metadata = json.loads(file.with_suffix(".json").read_bytes())
    if (metadata["sha256"] != digest(file) or metadata["panel"] != current.describe()
            or metadata["encoder"] != list(PINS[LANG[name]]) or metadata["batch"] != 1):
        raise ValueError("reserved vectors drift")
    with np.load(file, allow_pickle=False) as cache:
        queries = cache["vectors"]
    if not np.isfinite(queries).all() or len(queries) != len(current.dataset.queries):
        raise ValueError("incomplete queries")
    lookup.update({key: pos+len(matrix) for pos, key in enumerate(current.dataset.queries)})
    return current, lookup, np.concatenate((matrix, queries))


def encode(name):
    import onnxruntime as ort
    import tokenizers
    previous, current = panels(name)
    load_vectors(previous.dataset)
    print(current.describe(), flush=True)
    file = path_for(name)
    if file.exists():
        data_for(name)
        return
    began = perf_counter()
    encoder = Encoder(LANG[name])
    queries = current.dataset.queries
    vectors = encoder(queries)
    np.testing.assert_array_equal(vectors[::83], encoder(queries[::83]))
    with file.open("xb") as out:
        np.savez_compressed(out, vectors=vectors)
    write(file.with_suffix(".json"), dict(panel=current.describe(), sha256=digest(file),
          encoder=PINS[LANG[name]], batch=1, seconds=perf_counter()-began,
          ort=ort.__version__, tokenizers=tokenizers.__version__, numpy=np.__version__))


if __name__ == "__main__":
    for key in LANG:
        encode(key)
