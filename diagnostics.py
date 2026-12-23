"""Post-protocol comparisons. No tuning and no new held-out claim."""
import argparse
import csv
from pathlib import Path
import json

import numpy as np

from history import apply, stream, trace_id
from retention.metrics import bootstrap
from sources import BASE, digest

OUTPUT = BASE/"audit"
BACK = BASE/"selective/evaluation"
DOMAINS = ("multi", "risa")


def read(file):
    return json.loads(file.read_bytes())


def trace(directory, name):
    path = directory/(name+".npz")
    if digest(path) != read(path.with_suffix(".json"))["sha256"]:
        raise ValueError("rank drift")
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def reconstruct():
    from data import SEEDS
    from selective.sets import load_panel
    dataset = load_panel("cross").dataset
    meta = read(BACK/"cross.json")
    sizes = []
    for index, seed in enumerate(SEEDS):
        selected, owners = dataset.history(seed)
        groups = apply(selected, stream(selected, seed), 4)
        if trace_id(groups) != meta["history"][index]["stages"]["four"]["snapshot"]:
            raise ValueError("cross history drift")
        sizes.append(np.array(list(map(len, groups)), dtype="i")[np.argsort(owners)])
    return np.stack(sizes)


def diagnose():
    data = trace(BACK, "cross")
    with np.load(OUTPUT/"support.npz", allow_pickle=False) as raw:
        sizes = raw["sizes"]
    methods = dict(zip(data["methods"], data["ranks"][1, :, :, :, 0], strict=True))
    old, new, judge = [methods[key] for key in ("initial", "equal", "gate")]
    seed = np.arange(3)[:, None]
    truth = data["truth"]
    save = (old == truth) & (judge != new)
    block = (new == truth) & (judge != new)
    return dict(single_catalog=float((sizes == 1).mean()), single_target=float((sizes[:, truth] == 1).mean()),
                rescued=int(save.sum()), prevented=int(block.sum()),
                saved_by_original_size=np.bincount(sizes[seed, old][save], minlength=6)[1:].tolist(),
                blocked_by_original_size=np.bincount(sizes[seed, old][block], minlength=6)[1:].tolist(),
                blocked_by_new_size=np.bincount(sizes[seed, new][block], minlength=6)[1:].tolist())


def comparisons(stage, offset):
    folder = BASE/stage/"evaluation"
    estimates = {}
    draws, secondary = [], []
    pairs = [("affine", "equal"), ("affine", "fixed"), ("affine", "bm25")]
    if stage == "retention":
        pairs.extend((("pin_affine", "equal"), ("pin_affine", "affine"), ("retention", "balanced")))
    for index, name in enumerate(DOMAINS):
        raw = trace(folder, name)
        labels = raw["truth"]
        rare = raw["support"][0][:, labels] == 1
        ranks = dict(zip(raw["methods"], raw["ranks"][0], strict=True))
        deltas = {}
        for first, second in pairs:
            baseline = ranks[second] == labels[None, :, None]
            new = ranks[first] == labels[None, :, None]
            for key, left, right in (("first", new[:, :, 0], baseline[:, :, 0]),
                                     ("four", new.any(2), baseline.any(2))):
                diff = left.astype("i")-right.astype("i")
                deltas[f"{first}-{second}:{key}"] = diff.mean(0)
                cold_rate = "singleton" if key == "first" else "single4"
                deltas[f"{first}-{second}:{cold_rate}"] = (diff*rare).sum(0)
        draws.append(bootstrap(deltas, raw["clusters"], rare.sum(0), 15913+offset+index))
        secondary.append(bootstrap(deltas, labels, rare.sum(0), 33093+offset+index))
        estimates[name] = {key: float(values.sum()/rare.sum() if ":single" in key else values.mean())
                           for key, values in deltas.items()}
    combined, sensitivity = np.mean(draws, 0), np.mean(secondary, 0)
    output = {}
    for index, key in enumerate(estimates["multi"]):
        values = {name: row[key] for name, row in estimates.items()}
        if abs(float(np.mean(list(values.values())))-float(combined[:, index].mean())) > .02:
            raise ValueError("bootstrap center and observed ratio disagree: "+key)
        output[key] = dict(delta=float(np.mean(list(values.values()))), domains=values,
                           ci95=np.percentile(combined[:, index], [2.5, 97.5]).tolist(),
                           by_address=np.percentile(sensitivity[:, index], [2.5, 97.5]).tolist())
    return output


def table(destination):
    columns = ["study", "dataset", "stage", "reader", "first", "four", "gains", "losses", "first_seed",
               "macro", "singleton", "single4"]
    with destination.open("x", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for stage, tag in (("", "A"), ("selective", "B"), ("adaptive", "C"), ("retention", "D")):
            report = read(BASE/stage/"evaluation"/"metrics.json")
            for name, domain in report["domains"].items():
                for phase, arms in domain["stages"].items():
                    for method, values in arms.items():
                        row = {key: values.get(key) for key in columns[4:]}
                        row.update(study=tag, dataset=name, stage=phase, reader=method,
                                   first_seed=values.get("seed0", values.get("first_seed")))
                        writer.writerow(row)


def audit():
    return dict(cross=diagnose(), adaptive=comparisons("adaptive", 0), retention=comparisons("retention", 10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save:
        OUTPUT.mkdir(exist_ok=True)
        if not (OUTPUT/"support.npz").exists():
            with (OUTPUT/"support.npz").open("xb") as target:
                np.savez_compressed(target, sizes=reconstruct())
        if not (OUTPUT/"measures.csv").exists():
            table(OUTPUT/"measures.csv")
        with (OUTPUT/"diagnostics.json").open("x", encoding="utf8") as destination:
            json.dump(audit(), destination, indent=2, allow_nan=False)
    results = audit()
    if results != read(OUTPUT/"diagnostics.json"):
        raise ValueError("diagnostic drift")
    print(results["cross"])
    for study in ("adaptive", "retention"):
        for key, values in results[study].items():
            if key.startswith(("affine-equal", "affine-fixed:first", "pin_affine-equal")):
                print(study, key, *np.round(100*np.array([values["delta"], *values["ci95"], *values["by_address"]]), 3))
