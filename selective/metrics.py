"""Independent, text-free scoring from ranked addresses, not a rerun of the models."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from metrics import sample, proof
from sources import digest

HERE = Path(__file__).resolve().parent
PANEL = HERE/"evaluation"
PRIMARY = ("stack", "squad", "cross")
STAGES = ("one", "four", "noise", "all")
FIXED = ("initial", "equal", "bm25", "dense", "word", "gap", "mix10", "mix20", "mix30", "mix40", "mix50")
METHODS = (*FIXED, "plain", "guard", "linear", "scores", "gate")
EVIDENCE = ("linear", "scores", "gate", "gap", "new_gap", "old_gap")
RATES = ("first", "four", "losses", "gains", "utility", "conditional", "saved", "blocked", "moved",
         "added_four", "lost_four", "seed0", "initial", "flips")
COSTS = (.5, 1., 1.5, 2., 3., 4.)


def read(path):
    return json.loads(path.read_bytes())


def load_results(run, name, registry):
    path = run/(name+".npz")
    meta = read(path.with_suffix(".json"))
    if digest(path) != meta["sha256"] or meta["dataset"] != registry["descriptors"][name]:
        raise ValueError("ranking or panel changed")
    with np.load(path, allow_pickle=False) as values:
        data = dict(values)
    for key, names in (("methods", METHODS), ("evidence", EVIDENCE), ("stages", STAGES),
                       ("seeds", (1823, 2593, 3329))):
        if tuple(data[key]) != names or tuple(registry[key]) != names:
            raise ValueError("incomplete design: "+key)
    target = data["truth"]
    number = meta["dataset"]["queries"]
    count = meta["dataset"]["groups"]
    groups = data["clusters"]
    orders, details = data["ranks"], data["proof"]
    if (orders.shape != (4, len(METHODS), 3, number, 4) or details.shape != (4, len(EVIDENCE), 3, number)
            or target.shape != (number,) or groups.shape != (number,) or not np.isfinite(details).all()
            or len(set(groups)) != meta["dataset"]["clusters"]):
        raise ValueError("alignment")
    if not np.array_equal(orders[:, 0], np.broadcast_to(orders[0, 0], orders[:, 0].shape)):
        raise ValueError("initial prediction changed")
    if ((orders < -1).any() or (orders >= count).any() or (target >= count).any() or (target < 0).any()
            or (orders[:, [pos for pos, tag in enumerate(METHODS) if tag != "bm25"]] < 0).any()):
        raise ValueError("rank bounds")
    sorted_ids = np.sort(orders, axis=-1)
    if (((np.diff(sorted_ids, axis=-1) == 0) & (sorted_ids[..., 1:] >= 0)).any() or
            (np.diff((orders >= 0).astype("i"), axis=-1) > 0).any()):
        raise ValueError("duplicate or invalid padding")
    return data, meta


def summarize(prior, equal, ranks, target):
    old = prior == target
    hit = ranks[:, :, 0] == target
    top4 = (ranks == target[None, :, None]).any(2)
    base = equal[:, :, 0] == target
    base4 = (equal == target[None, :, None]).any(2)
    gained = ~old & hit
    lost = old & ~hit
    restored = ~base & hit & old
    rejected = base & ~hit & ~old
    switched = ranks[:, :, 0] != equal[:, :, 0]
    mean = dict(first=hit.mean(0), four=top4.mean(0), gains=gained.mean(0), losses=lost.mean(0))
    mean["utility"] = mean["first"]-.5*mean["losses"]
    results = {key: float(values.mean()) for key, values in mean.items()}
    results.update(conditional=float(lost.sum()/old.sum()) if old.any() else None,
                   saved=float(restored.mean()), blocked=float(rejected.mean()), moved=float(switched.mean()),
                   added_four=float((top4 & ~base4).mean()), lost_four=float((~top4 & base4).mean()),
                   seed0=float(hit[0].mean()), initial=float(old.mean()), flips=float((prior != ranks[:, :, 0]).mean()),
                   hits=hit.sum(1).tolist(), gains_count=gained.sum(1).tolist(), losses_count=lost.sum(1).tolist(),
                   saved_count=restored.sum(1).tolist(), blocked_count=rejected.sum(1).tolist(),
                   moved_count=switched.sum(1).tolist(), initial_count=old.sum(1).tolist())
    if not np.allclose(mean["first"]-old.mean(0), mean["gains"]-mean["losses"], atol=1.e-10):
        raise ValueError("net gain mismatch")
    return results, mean


def alternative(prior, equal, action):
    rows = equal.copy()
    for seed, item in zip(*np.nonzero(action & (prior != equal[:, :, 0])), strict=True):
        choice = prior[seed, item]
        other = rows[seed, item]
        rows[seed, item] = [choice, *other[other != choice][:3]]
    return rows


def match(prior, equal, evidence, number):
    actions = np.zeros_like(prior, dtype=bool)
    for index, budget in enumerate(number):
        conflict = np.flatnonzero(prior[index] != equal[index, :, 0])
        order = np.argsort(-evidence[index, conflict], kind="stable")
        actions[index, conflict[order[:budget]]] = True
    return alternative(prior, equal, actions)


def contrasts(values):
    rows = {}
    for other in (*FIXED, "plain", "guard", "linear", "scores"):
        for rate in ("first", "four", "losses", "gains", "utility"):
            rows[f"gate-{other}:{rate}"] = values["gate"][rate]-values[other][rate]
    for other in ("linear", "scores", "equal", "plain", "guard", "mix10", "gap"):
        for rate in ("first", "four", "utility"):
            rows[f"{other}-bm25:{rate}"] = values[other][rate]-values["bm25"][rate]
    for other in ("linear", "scores", "gap", "new_gap", "old_gap"):
        rows[f"matched-{other}:utility"] = values["gate"]["utility"]-values["matched_"+other]["utility"]
    return rows


def confidence(matrix, draws):
    return {key: proof(delta, draws[:, index]) for index, (key, delta) in enumerate(matrix.items())}


def score(run, name, registry, offset):
    data, meta = load_results(run, name, registry)
    target = data["truth"]
    prior = data["ranks"][0, 0, :, :, 0]
    phases = {}
    for phase, stage in enumerate(STAGES):
        ranks = dict(zip(METHODS, data["ranks"][phase], strict=True))
        evidence = dict(zip(EVIDENCE, data["proof"][phase], strict=True))
        equal = ranks["equal"]
        summaries, values = {}, {}
        for method, order in ranks.items():
            summaries[method], values[method] = summarize(prior, equal, order, target)
            if method in ("gate", "linear", "scores", "gap"):
                bias = math.log(1.5) if method != "gap" else 0.
                np.testing.assert_array_equal(order, alternative(prior, equal, evidence[method]+bias > 0))
        phases[stage] = summaries
        if stage != "four":
            continue
        for price in COSTS:
            order = alternative(prior, equal, evidence["gate"]+math.log(price) > 0)
            summaries[f"cost{price:g}"], _ = summarize(prior, equal, order, target)
        if summaries["cost1.5"] != summaries["gate"]:
            raise ValueError("point on curve differs")
        summaries["promote_all"], _ = summarize(prior, equal, alternative(prior, equal, True), target)
        budget = summaries["gate"]["moved_count"]
        for arm in ("linear", "scores", "gap", "new_gap", "old_gap"):
            statistic = -evidence[arm] if arm == "new_gap" else evidence[arm]
            order = match(prior, equal, statistic, budget)
            key = "matched_"+arm
            summaries[key], values[key] = summarize(prior, equal, order, target)
            if summaries[key]["moved_count"] != budget:
                raise ValueError("unmatched decision count")
        conflict = prior != equal[:, :, 0]
        decisions = dict(conflicts=conflict.sum(1).tolist(),
                         old=((prior == target) & conflict).sum(1).tolist(),
                         new=((equal[:, :, 0] == target) & conflict).sum(1).tolist(),
                         neither=((prior != target) & (equal[:, :, 0] != target) & conflict).sum(1).tolist())
        changes = contrasts(values)
        arrays = np.stack(list(changes.values()))
        draws = sample(arrays, data["clusters"], 39217+offset)
        sensitivity = sample(arrays, target, 7283+offset)
        paired = confidence(changes, draws)
    payload = dict(count=len(target), clusters=len(set(data["clusters"])), addresses=len(set(target)),
                   writes=[sum(log["writes"]) for log in meta["history"]], decisions=decisions, stages=phases,
                   differences=paired)
    return payload, draws, sensitivity


def assess(run=PANEL):
    registered = read(run/"lock.json")
    for name, expected in registered["sources"].items():
        if digest(HERE/name) != expected:
            raise ValueError("locked file changed: "+name)
    domains, samples, secondary = {}, [], []
    for index, name in enumerate(PRIMARY):
        domains[name], draws, sensitivity = score(run, name, registered, index)
        samples.append(draws)
        secondary.append(sensitivity)
    aggregate = {}
    for stage in STAGES:
        means = {}
        for arm in domains[PRIMARY[0]]["stages"][stage]:
            rows = [value["stages"][stage][arm] for value in domains.values()]
            means[arm] = {rate: float(np.mean([item[rate] for item in rows])) for rate in RATES}
        aggregate[stage] = means
    deltas = {key: np.array([domain["differences"][key]["delta"] for domain in domains.values()])
              for key in domains[PRIMARY[0]]["differences"]}
    changes = confidence(deltas, np.mean(samples, axis=0))
    alternative_clusters = confidence(deltas, np.mean(secondary, axis=0))
    rows = aggregate["four"]
    net = {arm: rows[arm]["first"]-rows["initial"]["first"] for arm in ("gate", "equal")}
    reduction = 1.-rows["gate"]["losses"]/rows["equal"]["losses"] if rows["equal"]["losses"] else 0.
    rules = dict(fewer=changes["gate-equal:losses"]["ci95"][1] < 0,
                 noninferior=changes["gate-equal:first"]["ci95"][0] > -.015,
                 worst=all(item["differences"]["gate-equal:first"]["delta"] >= -.03 for item in domains.values()),
                 retained=net["equal"] > 0 and net["gate"] >= .8*net["equal"], magnitude=reduction >= .2)
    selected = {0: "equal", 100: "initial"}.get(registered["mix"], f"mix{registered['mix']}")
    value = {arm: changes[f"gate-{arm}:utility"]["ci95"][0] > 0 for arm in ("equal", selected, "linear")}
    fixed = {arm: changes[f"gate-{arm}:first"]["delta"] >= .01 and
                  changes[f"gate-{arm}:first"]["ci95"][0] > 0 and
                  changes[f"gate-{arm}:four"]["delta"] >= 0 for arm in FIXED}
    useful = value["equal"] and value[selected]
    return dict(domains=domains, aggregate=aggregate, differences=changes, alternative_clusters=alternative_clusters,
                reduction=reduction, net=net, tests=rules, stability=all(rules.values()), superiority=value,
                learned=useful, nonlinear=useful and value["linear"], fixed=fixed, mix=selected,
                change_default=all(rules.values()) and all(fixed.values()))


def show(report):
    for domain, summary in report["domains"].items():
        print(domain, summary["count"], summary["writes"])
        for mode in ("initial", "equal", "linear", "gate"):
            metrics = summary["stages"]["four"][mode]
            print(mode, *[round(metrics[rate]*100, 3) for rate in ("first", "losses", "gains", "four")])
    print("equal domains: first four losses gains utility")
    for mode, metrics in report["aggregate"]["four"].items():
        print(mode, *[round(metrics[rate]*100, 3) for rate in RATES[:5]])
    print(report["tests"], report["superiority"], "default", report["change_default"])
    for key in ("gate-equal:first", "gate-equal:four", "gate-equal:losses", "gate-equal:gains",
                "gate-equal:utility", f"gate-{report['mix']}:utility", "gate-linear:utility"):
        row = report["differences"][key]
        print(key, *np.round(100*np.array([row["delta"], *row["ci95"]]), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PANEL)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    current = assess(args.out)
    output = args.out/"metrics.json"
    if args.save:
        with output.open("x", encoding="utf8") as destination:
            json.dump(current, destination, indent=2, allow_nan=False)
    elif read(output) != current:
        raise ValueError("scoring drift")
    show(current)
