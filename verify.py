"""Offline reproduction and inference-artifact checks. Requires only Python 3.11+ and NumPy."""
import json
from pathlib import Path
import tempfile

import numpy as np

import metrics
from selective import metrics as selective
from adaptive import metrics as adaptive
from retention import metrics as retention
from diagnostics import audit, table
from sources import BASE, M3_ROOT, digest


def read(path):
    return json.loads(path.read_bytes())


def same(observed, expected, name):
    if type(expected) is dict:
        if observed.keys() != expected.keys():
            raise ValueError("missing results: "+name)
        for field in expected:
            same(observed[field], expected[field], name+"."+field)
    elif type(expected) is list:
        if len(observed) != len(expected):
            raise ValueError("truncated list: "+name)
        for index, (actual, reference) in enumerate(zip(observed, expected, strict=True)):
            same(actual, reference, f"{name}[{index}]")
    elif type(expected) is float:
        if not np.isfinite(observed) or abs(observed-expected) > 1.e-10:
            raise ValueError("numeric drift: "+name)
    elif observed != expected:
        raise ValueError("decision drift: "+name)


def checked(folder, items):
    for file, expected in items.items():
        if digest(folder/file) != expected:
            raise ValueError("file changed: "+str(folder/file))


def prove_models():
    for label in ("", "selective", "adaptive", "retention"):
        parent = BASE/label
        folder = parent/"trained"
        checked(folder, read(folder/"complete.json"))
        checked(parent, read(folder/"lock.json")["sources"])
        for path in folder.glob("*.npz"):
            with np.load(path, allow_pickle=False) as data:
                if not all(np.isfinite(values).all() for values in data.values()):
                    raise ValueError("model parameters: "+path.name)
    previous = read(BASE/"evaluation/lock.json")
    for tag, fingerprint in previous["old"].items():
        file = M3_ROOT/"transfer/replay"/(tag+".npz")
        if digest(file) != fingerprint:
            raise ValueError("M3 reference changed")
        with np.load(file, allow_pickle=False) as control, np.load(BASE/"evaluation"/(tag+".npz"), allow_pickle=False) as actual:
            np.testing.assert_array_equal(control["ranks"][:3, 0], actual["ranks"][:3, 0])
            np.testing.assert_array_equal(control["truth"], actual["truth"])


def check_choice():
    from retention.selection import choose, DEV
    selected = read(BASE/"retention/trained/selection.json")
    same(choose(DEV), selected, "selection")
    if selected["weight"] != read(BASE/"retention/evaluation/lock.json")["weight"]:
        raise ValueError("external selection drift")
    for name in ("multi", "risa"):
        with np.load(BASE/f"adaptive/evaluation/{name}.npz", allow_pickle=False) as before, np.load(
                BASE/f"retention/evaluation/{name}.npz", allow_pickle=False) as after:
            np.testing.assert_array_equal(before["support"], after["support"])


def independent_counts(report, study):
    for name, result in report["domains"].items():
        with np.load(BASE/study/"evaluation"/(name+".npz"), allow_pickle=False) as raw:
            columns = raw["methods"].tolist()
            truth = raw["truth"]
            order = raw["ranks"]
            for phase, stage in enumerate(raw["stages"].tolist()):
                rows = result["stages"][stage]
                for index, arm in enumerate(columns):
                    winning = order[phase, index] == truth[None, :, None]
                    stats = rows[arm]
                    same(float(winning[:, :, 0].sum()/truth.size/3), stats["first"], arm+" first")
                    same(float(winning.any(-1).sum()/truth.size/3), stats["four"], arm+" four")
                    if study == "retention":
                        mask = raw["support"][phase][:, truth] == 1
                        same(float(winning[:, :, 0][mask].mean()), stats["singleton"], arm+" cold")
                        same(float(winning.any(-1)[mask].mean()), stats["single4"], arm+" cold4")


def extra_check(extra, report, study):
    for tag, detail in extra[study].items():
        readers, rate = tag.split(":")
        left, right = readers.split("-")
        for name, stored in detail["domains"].items():
            rows = report["domains"][name]["stages"]["four"]
            if rate in rows[left]:
                measured = rows[left][rate]-rows[right][rate]
            else:
                with np.load(BASE/study/"evaluation"/(name+".npz"), allow_pickle=False) as raw:
                    truth = raw["truth"]
                    mask = raw["support"][0][:, truth] == 1
                    ranks = raw["ranks"][0]
                    def rate_for(arm):
                        picked = ranks[list(raw["methods"]).index(arm)]
                        return float((picked == truth[None, :, None]).any(2)[mask].mean())
                    measured = rate_for(left)-rate_for(right)
            same(measured, stored, tag)
        same(float(np.mean(list(detail["domains"].values()))), detail["delta"], tag+" mean")


def verify():
    prove_models()
    check_choice()
    print("weights, registration, M3 and D selection: OK", flush=True)
    reports = {}
    for label, study, calculate in (("A", "", lambda: metrics.review(BASE/"evaluation")),
                                    ("B", "selective", selective.assess),
                                    ("C", "adaptive", adaptive.assess),
                                    ("D", "retention", retention.assess)):
        fresh = calculate()
        same(fresh, read(BASE/study/"evaluation/metrics.json"), label)
        if study in ("adaptive", "retention"):
            independent_counts(fresh, study)
        reports[study] = fresh
        print(label, "all ranks, rates, intervals and decision criteria: OK", flush=True)
    extra = audit()
    same(extra, read(BASE/"audit/diagnostics.json"), "extra")
    for study in ("adaptive", "retention"):
        extra_check(extra, reports[study], study)
    with tempfile.TemporaryDirectory() as folder:
        destination = Path(folder)/"table.csv"
        table(destination)
        if digest(destination) != digest(BASE/"audit/measures.csv"):
            raise ValueError("CSV drift")
    test = read(BASE/"audit/parity.json")
    if test["count"] != 1400 or test["count"] != test["same"]:
        raise ValueError("online reader mismatch")
    checks = read(BASE/"audit/ui.json")
    if checks["externalPageRequests"] or checks["jsErrors"] or not checks["review"]:
        raise ValueError("browser acceptance")
    print("diagnostics, grouped denominators, CSV and runtime records: OK")
    if (BASE/"MANIFEST.json").is_file():
        checked(BASE, read(BASE/"MANIFEST.json"))
        print("packaged file hashes: OK")


if __name__ == "__main__":
    verify()
