"""Text-free, paired audit for uneven-support catalogs. No training imports."""
import argparse
import json
from pathlib import Path

import numpy as np

from metrics import proof, sample
from sources import digest

HERE = Path(__file__).resolve().parent
PANEL = HERE/"evaluation"
PRIMARY = ("multi", "risa")
KNOWN = ("stack", "squad")
METHODS = ("initial", "equal", "bm25", "dense", "word", "count", "fixed", "fixed64", "plain", "guard",
           "gate", "adaptive", "blind", "balanced", "affine")
STAGES = ("four", "noise", "all")
MEASURES = ("first", "four", "gains", "losses", "singleton", "multiple", "macro", "seed0")


def read(file):
    return json.loads(file.read_bytes())


def validated(run, name, registry):
    path = run/(name+".npz")
    meta = read(path.with_suffix(".json"))
    if digest(path) != meta["sha256"] or meta["dataset"] != registry["panels"][name]:
        raise ValueError("ranking or dataset change: "+name)
    with np.load(path, allow_pickle=False) as records:
        data = dict(records)
    expected = STAGES[:1] if name in KNOWN else STAGES
    if tuple(data["stages"]) != expected or tuple(data["methods"]) != METHODS or tuple(data["seeds"]) != (1823, 2593, 3329):
        raise ValueError("incomplete arms")
    phases, addresses, count = len(expected), meta["dataset"]["groups"], meta["dataset"]["queries"]
    ranks, options = data["ranks"], data["candidates"]
    sizes, target, groups = data["support"], data["truth"], data["clusters"]
    if (sizes.shape != (phases, 3, addresses) or not (sizes > 0).all() or target.shape != (count,)
            or groups.shape != target.shape or ranks.shape != (phases, len(METHODS), 3, count, 4)
            or options.shape != (phases, 3, count, min(64, addresses))):
        raise ValueError("shape mismatch")
    if (len(set(groups)) != meta["dataset"]["clusters"] or (target >= addresses).any() or (target < 0).any()
            or (ranks < -1).any() or (ranks >= addresses).any() or (options >= addresses).any()
            or (options < 0).any() or (np.diff(np.sort(options, axis=-1), axis=-1) == 0).any()):
        raise ValueError("address error")
    if (ranks[:, [pos for pos, arm in enumerate(METHODS) if arm != "bm25"]] < 0).any():
        raise ValueError("unexpected abstention")
    ordered = np.sort(ranks, axis=-1)
    if (((np.diff(ordered, axis=-1) == 0) & (ordered[..., 1:] >= 0)).any()
            or (np.diff((ranks >= 0).astype("i"), axis=-1) > 0).any()):
        raise ValueError("invalid ranking")
    np.testing.assert_array_equal(ranks[:, 1], options[..., :4])
    np.testing.assert_array_equal(ranks[:, 0], np.broadcast_to(ranks[0, 0], ranks[:, 0].shape))
    for arm in ("adaptive", "affine", "blind", "balanced", "fixed64"):
        picks = ranks[:, METHODS.index(arm)]
        for slot in range(4):
            if not (options == picks[..., slot, None]).any(-1).all():
                raise ValueError("reintroduced source outside budget")
    for index, seed_history in enumerate(meta["history"]):
        for code, stage in enumerate(expected):
            if sizes[code, index].sum() != seed_history["stages"][stage]["keys"]:
                raise ValueError("write count")
    return data, meta


def compute(order, target, old, single):
    hits = order == target[None, :, None]
    first, four = hits[:, :, 0], hits.any(-1)
    gain, loss = ~old & first, old & ~first
    stats = dict(first=first.mean(0), four=four.mean(0), losses=loss.mean(0), gains=gain.mean(0))
    if not np.allclose(stats["first"]-old.mean(0), stats["gains"]-stats["losses"], atol=1.e-10):
        raise ValueError("flip accounting")
    rows = {label: float(values.mean()) for label, values in stats.items()}
    _, inverse = np.unique(target, return_inverse=True)
    macro = np.bincount(inverse, weights=stats["first"])/np.bincount(inverse)
    rows.update(macro=float(macro.mean()), singleton=float(first[single].mean()) if single.any() else None,
                multiple=float(first[~single].mean()) if (~single).any() else None,
                seed0=float(first[0].mean()), initial=float(old.mean()),
                hits=first.sum(1).tolist(), gains_count=gain.sum(1).tolist(), losses_count=loss.sum(1).tolist(),
                initial_count=old.sum(1).tolist(), single_hits=(first & single).sum(1).tolist())
    return rows, stats


def intervals(changes, samples):
    return {key: proof(delta, samples[:, index]) for index, (key, delta) in enumerate(changes.items())}


def domain(run, name, registry, offset):
    data, metadata = validated(run, name, registry)
    target = data["truth"]
    old = data["ranks"][0, 0, :, :, 0] == target
    result = dict(questions=len(target), sessions=len(set(data["clusters"])), targets=len(set(target)),
                  addresses=metadata["dataset"]["groups"], writes=[sum(item["writes"]) for item in metadata["history"]],
                  stages={}, support={})
    for phase, stage in enumerate(data["stages"]):
        rows, values = {}, {}
        sizes = data["support"][phase]
        single = sizes[:, target] == 1
        ceiling = (data["candidates"][phase] == target[None, :, None]).any(-1)
        result["support"][str(stage)] = dict(ceiling=float(ceiling.mean()), catalog_single=float((sizes == 1).mean()),
                                             query_single=float(single.mean()), single_count=single.sum(1).tolist())
        for index, arm in enumerate(METHODS):
            rows[arm], values[arm] = compute(data["ranks"][phase, index], target, old, single)
        result["stages"][str(stage)] = rows
        if stage == "four":
            changes = {f"adaptive-{arm}:{key}": values["adaptive"][key]-values[arm][key]
                       for arm in METHODS if arm != "adaptive" for key in ("first", "four", "losses", "gains")}
            delta = np.stack(list(changes.values()))
            main = sample(delta, data["clusters"], 142568+offset)
            by_address = sample(delta, target, 71429+offset)
            result["differences"] = intervals(changes, main)
    return result, main, by_address


def assess(run=PANEL):
    registry = read(run/"lock.json")
    for name, expected in registry["sources"].items():
        if digest(HERE/name) != expected:
            raise ValueError("protocol drift: "+name)
    domains, draws, secondary = {}, [], []
    for index, name in enumerate((*PRIMARY, *KNOWN)):
        domains[name], primary, sensitivity = domain(run, name, registry, index)
        if name in PRIMARY:
            draws.append(primary)
            secondary.append(sensitivity)
    aggregate = {}
    for stage in STAGES:
        aggregate[stage] = {arm: {key: float(np.mean([domains[name]["stages"][stage][arm][key]
                                                      for name in PRIMARY])) for key in MEASURES} for arm in METHODS}
    means = {key: np.array([domains[name]["differences"][key]["delta"] for name in PRIMARY])
             for key in domains[PRIMARY[0]]["differences"]}
    changes = intervals(means, np.mean(draws, axis=0))
    by_address = intervals(means, np.mean(secondary, axis=0))
    gain = changes["adaptive-equal:first"]
    main = dict(minimum=gain["delta"] >= .02, paired=gain["ci95"][0] > 0,
                every=all(domains[name]["differences"]["adaptive-equal:first"]["delta"] > 0 for name in PRIMARY),
                list=changes["adaptive-equal:four"]["delta"] >= 0,
                regressions=changes["adaptive-equal:losses"]["ci95"][1] < .015)
    controls = {arm: changes[f"adaptive-{arm}:first"]["ci95"][0] > 0
                for arm in ("fixed", "fixed64", "plain", "affine")}
    rare = {}
    for name in PRIMARY:
        rows = domains[name]["stages"]["four"]
        rare[name] = rows["adaptive"]["singleton"]-rows["equal"]["singleton"] >= -.03
    transfer = {name: domains[name]["differences"]["adaptive-equal:first"]["delta"] >= -.01 for name in KNOWN}
    useful = all(main.values())
    extra = useful and all(controls.values())
    return dict(domains=domains, aggregate=aggregate, differences=changes, by_address=by_address,
                weight=registry["weight"], main=main, useful=useful, controls=controls, extra=extra, rare=rare,
                transfer=transfer, universal=extra and all(rare.values()) and all(transfer.values()))


def show(report):
    for key, values in report["domains"].items():
        print(key, values["writes"], values["support"]["four"])
        for name in ("equal", "fixed", "plain", "adaptive"):
            print(name, *np.round([100*values["stages"]["four"][name][item] for item in MEASURES], 2))
    for name, values in report["aggregate"]["four"].items():
        print(name, *np.round([100*values[key] for key in MEASURES], 2))
    for key in ("adaptive-equal:first", "adaptive-equal:four", "adaptive-equal:losses", "adaptive-equal:gains",
                "adaptive-fixed:first", "adaptive-fixed64:first", "adaptive-plain:first", "adaptive-affine:first"):
        result = report["differences"][key]
        print(key, *np.round(100*np.array([result["delta"], *result["ci95"]]), 3))
    print(report["main"], report["controls"], report["rare"], report["transfer"], "default", report["universal"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PANEL)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    report = assess(args.out)
    file = args.out/"metrics.json"
    if args.save:
        with file.open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
    elif report != read(file):
        raise ValueError("scoring drift")
    show(report)
