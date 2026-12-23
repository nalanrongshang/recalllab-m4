"""Recompute all performance measures, including paired ratio intervals on single-key cases."""
import argparse
import json
from pathlib import Path
import numpy as np

from adaptive.metrics import compute
from sources import digest

HERE = Path(__file__).resolve().parent
PANEL = HERE/"evaluation"
PRIMARY = ("multi", "risa")
STAGES = ("four", "noise", "all")
HEADS = ("adaptive", "affine", "balanced", "retention")
METHODS = ("initial", "equal", "bm25", "fixed", "fixed64", *HEADS,
           *(f"{policy}_{arm}" for policy in ("pin", "tail") for arm in HEADS))
RATES = ("first", "four", "losses", "gains", "singleton", "single4", "macro", "multiple", "seed0")
INTERVALS = ("first", "four", "losses", "gains", "singleton", "single4")


def read(path):
    return json.loads(path.read_bytes())


def validated(folder, name, lock):
    path = folder/(name+".npz")
    meta = read(path.with_suffix(".json"))
    prior = HERE/"../adaptive/evaluation"/(name+".json")
    if digest(path) != meta["sha256"] or digest(prior) != lock["inputs"][name][2]:
        raise ValueError("input drift")
    if meta["history"] != read(prior)["history"]:
        raise ValueError("different history")
    with np.load(path, allow_pickle=False) as source:
        data = dict(source)
    for field, items in (("methods", METHODS), ("stages", STAGES), ("seeds", (1823, 2593, 3329))):
        if tuple(data[field]) != items or tuple(lock[field]) != items:
            raise ValueError("changed design")
    ranks, options, sizes = data["ranks"], data["candidates"], data["support"]
    count, addresses = meta["dataset"]["queries"], meta["dataset"]["groups"]
    if (ranks.shape != (3, len(METHODS), 3, count, 4) or options.shape != (3, 3, count, 64)
            or sizes.shape != (3, 3, addresses) or (sizes <= 0).any() or data["truth"].shape != (count,)
            or data["clusters"].shape != (count,) or len(set(data["clusters"])) != meta["dataset"]["clusters"]):
        raise ValueError("unaligned evaluation")
    if ((ranks < -1).any() or (ranks >= addresses).any() or (options < 0).any() or (options >= addresses).any()
            or (data["truth"] < 0).any() or (data["truth"] >= addresses).any()
            or (np.diff(np.sort(options, axis=-1), axis=-1) == 0).any()):
        raise ValueError("bad address")
    ordered = np.sort(ranks, axis=-1)
    if (((np.diff(ordered, axis=-1) == 0) & (ordered[..., 1:] >= 0)).any()
            or (ranks[:, [index for index, arm in enumerate(METHODS) if arm != "bm25"]] < 0).any()
            or (np.diff((ranks >= 0).astype("i"), axis=-1) > 0).any()):
        raise ValueError("invalid order")
    np.testing.assert_array_equal(ranks[:, 1], options[..., :4])
    np.testing.assert_array_equal(ranks[:, 0], np.broadcast_to(ranks[0, 0], ranks[:, 0].shape))
    for index in range(METHODS.index("fixed64"), len(METHODS)):
        for column in range(4):
            if not (options == ranks[:, index, :, :, column, None]).any(-1).all():
                raise ValueError("outside shortlist")
    for phase, stage in enumerate(STAGES):
        for seed, row in enumerate(meta["history"]):
            if int(sizes[phase, seed].sum()) != row["stages"][stage]["keys"]:
                raise ValueError("key count")
            base = ranks[phase, 1, seed]
            mask = sizes[phase, seed][base] == 1
            for tag in HEADS:
                pinned = ranks[phase, METHODS.index("pin_"+tag), seed]
                tail = ranks[phase, METHODS.index("tail_"+tag), seed]
                np.testing.assert_array_equal(pinned[mask], base[mask])
                if not (tail[:, None, :] == base[:, :, None]).any(-1)[mask].all():
                    raise ValueError("missing retained candidate")
    return data, meta


def bootstrap(effects, groups, denominator, seed):
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    rare = np.bincount(inverse, weights=denominator)
    cold = np.asarray([key.rsplit(":", 1)[-1] in ("singleton", "single4") for key in effects])
    sums = np.stack([np.bincount(inverse, weights=values) for values in effects.values()], 1)
    generator = np.random.default_rng(seed)
    output = []
    for _ in range(50):
        selected = generator.integers(len(counts), size=(200, len(counts)))
        multiplicity = np.zeros(selected.shape, "d")
        np.add.at(multiplicity, (np.arange(200)[:, None], selected), 1)
        totals = multiplicity@sums
        sizes = multiplicity@rare
        if not (sizes > 0).all():
            raise ValueError("undefined cold bootstrap draw")
        totals[:, cold] /= sizes[:, None]
        totals[:, ~cold] /= (multiplicity@counts)[:, None]
        output.append(totals)
    return np.concatenate(output)


def paired(rows, draws):
    results = {}
    for index, tag in enumerate(rows):
        arm, key = tag.split(":")
        results[tag] = dict(delta=rows[tag], ci95=np.percentile(draws[:, index], [2.5, 97.5]).tolist())
    return results


def assess_domain(folder, name, registry, offset):
    data, metadata = validated(folder, name, registry)
    target = data["truth"]
    old = data["ranks"][0, 0, :, :, 0] == target
    result = dict(questions=len(target), sessions=len(set(data["clusters"])), addresses=len(set(target)),
                  stages={}, support={})
    for phase, stage in enumerate(STAGES):
        sizes = data["support"][phase]
        single = sizes[:, target] == 1
        if not single.any():
            raise ValueError("no single-key observations")
        result["support"][stage] = dict(single=single.sum(1).tolist(),
            available=float((data["candidates"][phase] == target[None, :, None]).any(-1).mean()))
        rows, values = {}, {}
        for index, arm in enumerate(METHODS):
            order = data["ranks"][phase, index]
            rows[arm], values[arm] = compute(order, target, old, single)
            match = order == target[None, :, None]
            first, four = match[:, :, 0], match.any(-1)
            values[arm].update(singleton=(first & single).sum(0), single4=(four & single).sum(0))
            rows[arm].update(single4=float(four[single].mean()), single4_hits=(four & single).sum(1).tolist(),
                             four_hits=four.sum(1).tolist())
        result["stages"][stage] = rows
        if stage == "four":
            contrasts, points = {}, {}
            for arm in METHODS:
                if arm == "retention":
                    continue
                for key in INTERVALS:
                    label = f"retention-{arm}:{key}"
                    contrasts[label] = values["retention"][key]-values[arm][key]
                    points[label] = rows["retention"][key]-rows[arm][key]
            main = bootstrap(contrasts, data["clusters"], single.sum(0), 267099+offset)
            sensitivity = bootstrap(contrasts, target, single.sum(0), 67199+offset)
            result["differences"] = paired(points, main)
            result["by_address"] = paired(points, sensitivity)
    return result, main, sensitivity


def assess(folder=PANEL):
    lock = read(folder/"lock.json")
    for file, checksum in lock["sources"].items():
        if digest(HERE/file) != checksum:
            raise ValueError("registered file changed: "+file)
    results, draws, variants = {}, [], []
    for index, name in enumerate(PRIMARY):
        results[name], primary, secondary = assess_domain(folder, name, lock, index)
        draws.append(primary)
        variants.append(secondary)
    aggregate = {}
    for stage in STAGES:
        aggregate[stage] = {arm: {rate: float(np.mean([result["stages"][stage][arm][rate]
                             for result in results.values()])) for rate in RATES} for arm in METHODS}
    points = {tag: float(np.mean([result["differences"][tag]["delta"] for result in results.values()]))
              for tag in results[PRIMARY[0]]["differences"]}
    changes = paired(points, np.mean(draws, axis=0))
    sensitivity = paired(points, np.mean(variants, axis=0))
    cold = [result["differences"]["retention-equal:"+rate] for result in results.values()
            for rate in ("singleton", "single4")]
    first = changes["retention-equal:first"]
    checks = dict(selected=lock["selected"], practical=first["delta"] >= .02, positive=first["ci95"][0] > 0,
                  both=all(result["differences"]["retention-equal:first"]["delta"] > 0 for result in results.values()),
                  four=changes["retention-equal:four"]["delta"] >= 0,
                  rare=all(item["delta"] >= -.03 for item in cold),
                  improves_cold=changes["retention-balanced:single4"]["delta"] > 0)
    strict = all(item["ci95"][0] > -.03 for item in cold)
    accuracy = {arm: changes[f"retention-{arm}:first"]["ci95"][0] > -.015 for arm in ("affine", "fixed")}
    return dict(domains=results, aggregate=aggregate, differences=changes, by_address=sensitivity,
                weight=lock["weight"], criteria=checks, practical=all(checks.values()), strict=strict,
                noninferior=accuracy, deploy=all(checks.values()) and strict and all(accuracy.values()))


def show(results):
    for name, data in results["domains"].items():
        print(name, data["support"]["four"])
        for arm in ("equal", "balanced", "retention"):
            print(arm, *np.round([data["stages"]["four"][arm][key]*100 for key in RATES], 2))
    for arm, row in results["aggregate"]["four"].items():
        print(arm, *np.round([row[key]*100 for key in RATES], 2))
    for key in ("equal:first", "equal:four", "equal:singleton", "equal:single4", "affine:first",
                "fixed:first", "balanced:single4"):
        item = results["differences"]["retention-"+key]
        print(key, *np.round(100*np.array([item["delta"], *item["ci95"]]), 3))
    print(results["criteria"], "strict", results["strict"], "strong", results["noninferior"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PANEL)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    summary = assess(args.out)
    path = args.out/"metrics.json"
    if args.save:
        with path.open("x", encoding="utf8") as out:
            json.dump(summary, out, indent=2, allow_nan=False)
    elif read(path) != summary:
        raise ValueError("recalculation differs")
    show(summary)
