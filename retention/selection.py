"""Select one global training objective before running the reserved conversations."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from adaptive.reader import evidence, rerank
from adaptive.replay import PANEL as PREVIOUS, PRIMARY, KNOWN, input_data
from data import SEEDS
from history import apply, stream, trace_id
from retention.reader import GRID, HERE, RUN, model
from selective.reader import Memory, read_json
from selective.replay import write
from sources import digest

DEV = HERE/"development"


def verify(folder):
    for file, checksum in read_json(folder/"fitted.json").items():
        if digest(folder/file) != checksum:
            raise ValueError("fitted weights changed")
    for file, checksum in read_json(folder/"lock.json")["sources"].items():
        if digest(HERE/file) != checksum:
            raise ValueError("training sources changed")


def predict(name, folder, destination):
    panel, lookup, matrix = input_data(name)
    dataset = panel.dataset
    prior = read_json(PREVIOUS/(name+".json"))
    if digest(PREVIOUS/(name+".npz")) != prior["sha256"] or panel.describe() != prior["dataset"]:
        raise ValueError("previous test data changed")
    stored = []
    with np.load(PREVIOUS/(name+".npz"), allow_pickle=False) as reference:
        previous = reference["candidates"][0]
    for slot, seed in enumerate(SEEDS):
        readers = [model(seed, level, folder) for level in GRID]
        support, owners = dataset.history(seed)
        groups = apply(support, stream(support, seed), 4)
        if trace_id(groups) != prior["history"][slot]["stages"]["four"]["snapshot"]:
            raise ValueError("prior memory changed")
        bank = Memory(groups, matrix[[lookup[key] for group in groups for key in group]])
        parts = []
        block = 512 if len(groups) < 100 else 80
        for start in range(0, len(dataset.queries), block):
            queries = dataset.queries[start:start+block]
            batch = bank.compare(queries, matrix[[lookup[key] for key in queries]])
            selected, values = evidence(batch)
            np.testing.assert_array_equal(owners[selected], previous[slot, start:start+len(queries)])
            order = np.stack([owners[rerank(selected, reader(values))] for reader in readers]).astype("int16")
            parts.append(order)
        stored.append(np.concatenate(parts, axis=1))
    file = destination/(name+".npz")
    with file.open("xb") as out:
        np.savez_compressed(out, ranks=np.stack(stored, axis=1), grid=np.array(GRID))


def summarize(name, folder):
    with np.load(PREVIOUS/(name+".npz"), allow_pickle=False) as base:
        truth = base["truth"]
        old = base["ranks"][0]
        single = base["support"][0][:, truth] == 1
        balanced = old[list(base["methods"]).index("balanced")]
    with np.load(folder/(name+".npz"), allow_pickle=False) as candidates:
        np.testing.assert_array_equal(candidates["grid"], GRID)
        grid = candidates["ranks"]
    rows = {}
    for tag, ranks in [("equal", old[1]), *zip(map(str, GRID), grid, strict=True)]:
        match = ranks == truth[None, :, None]
        first, four = match[:, :, 0], match.any(-1)
        rows[tag] = dict(first=float(first.mean()), four=float(four.mean()),
                         cold_first=float(first[single].mean()), cold_four=float(four[single].mean()))
    return dict(rows=rows, cold=int(single.sum()), questions=len(truth),
                reproduction=dict(total=balanced.shape[0]*balanced.shape[1],
                                  first_drift=int((balanced[:, :, 0] != grid[0, :, :, 0]).sum()),
                                  rank_drift=int((balanced != grid[0]).any(-1).sum())))


def choose(folder):
    data = {name: summarize(name, folder) for name in (*PRIMARY, *KNOWN)}
    scores = {}
    for level in GRID:
        def compare(domain, metric, weight=level):
            rows = data[domain]["rows"]
            return rows["equal"][metric]-rows[str(weight)][metric]
        cold = [compare(name, metric)-.03 for name in PRIMARY for metric in ("cold_first", "cold_four")]
        pressure = [compare(name, "first")-.01 for name in KNOWN]
        violation = max([0., *cold, *pressure])
        quality = float(np.mean([data[name]["rows"][str(level)]["first"] for name in PRIMARY]))
        scores[str(level)] = dict(violation=violation, first=quality)
    weight = min(GRID, key=lambda level: (scores[str(level)]["violation"], -scores[str(level)]["first"], level))
    return dict(domains=data, choices=scores, weight=weight, passed=scores[str(weight)]["violation"] == 0.,
                files={name: digest(folder/(name+".npz")) for name in (*PRIMARY, *KNOWN)},
                source=digest(HERE/"selection.py"))


def run(folder, destination):
    verify(folder)
    destination.mkdir(exist_ok=False, parents=True)
    for name in (*PRIMARY, *KNOWN):
        start = perf_counter()
        predict(name, folder, destination)
        print(name, round(perf_counter()-start, 2), flush=True)
    selection = choose(destination)
    write(folder/"selection.json", selection)
    write(folder/"complete.json", {file.name: digest(file) for file in sorted(folder.iterdir())})
    print(selection["weight"], selection["passed"], selection["choices"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=DEV)
    options = parser.parse_args()
    run(options.models, options.out)
