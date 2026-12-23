"""Independent replay scoring. All rates are proportions, differences are paired."""
import argparse
import json
from pathlib import Path

import numpy as np

from sources import BASE, digest

PRIMARY = ("cic","doc","cmrc")
PREVIOUS = ("banking","massive")
METHODS = ("bm25","initial","centroid","centered","nearest","word","equal","ridge","dual",
           "plain","guard","dense_only","lex_only")
FIXED = METHODS[:9]
STAGES = ("zero","one","four","noise")
PANEL = BASE/"evaluation"


def safe_ratio(numerator,denominator):
    return float(numerator/denominator) if denominator else None


def auc(positive,negative):
    negative = np.sort(negative)
    low = np.searchsorted(negative,positive,"left")
    high = np.searchsorted(negative,positive,"right")
    return float(np.mean((low+high)*.5)/len(negative))


def sample(delta,groups,seed):
    labels,inverse = np.unique(groups,return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.bincount(inverse)
    means = np.stack([np.bincount(inverse,weights=row) for row in delta],axis=1)
    samples = []
    for start in range(0,10000,200):
        picks = rng.integers(len(labels),size=(200,len(labels)))
        multiplicity = np.zeros(picks.shape,"d")
        np.add.at(multiplicity,(np.arange(200)[:,None],picks),1)
        samples.append((multiplicity@means)/(multiplicity@counts)[:,None])
    return np.concatenate(samples,axis=0)


def proof(values,draws):
    return dict(delta=float(values.mean()),ci95=np.percentile(draws,[2.5,97.5]).tolist())


def load_results(run,name):
    file = run/(name+".npz")
    metadata = json.loads(file.with_suffix(".json").read_bytes())
    if digest(file)!=metadata["digest"]:
        raise ValueError("ranking digest "+name)
    with np.load(file,allow_pickle=False) as archive:
        raw = dict(archive)
    if tuple(raw["stages"])!=STAGES or tuple(raw["methods"])!=METHODS:
        raise ValueError("changed scoring arms")
    target = raw["truth"]
    count = len(target)
    classes = int(raw["classes"])
    full = count+len(raw["missing"])
    if classes!=metadata["dataset"]["groups"] or count!=metadata["dataset"]["queries"]:
        raise ValueError("dataset descriptor")
    ranks = raw["ranks"]
    if ranks.shape!=(len(STAGES),len(METHODS),3,full,4) or raw["gap"].shape!=ranks.shape[:-1]:
        raise ValueError("missing evaluations")
    if (target<0).any() or (target>=classes).any() or (ranks>=classes).any() or (ranks < -1).any():
        raise ValueError("unknown source")
    if (ranks[:,1:]<0).any() or (np.diff((ranks>=0).astype("i"),axis=-1)>0).any():
        raise ValueError("invalid padding")
    ordered = np.sort(ranks,axis=-1)
    if ((np.diff(ordered,axis=-1)==0)&(ordered[...,1:]!=-1)).any():
        raise ValueError("duplicate source")
    if not np.isfinite(raw["gap"]).all() or (raw["gap"]<0).any():
        raise ValueError("bad margin")
    initial = ranks[:,METHODS.index("initial")]
    if not (initial==initial[0]).all():
        raise ValueError("baseline changed during replay")
    return raw,metadata


def compare(initial,ranks,truth):
    hits = ranks==truth[None,:,None]
    top = hits[:,:,0]
    four = hits.any(axis=-1)
    old = initial==truth[None,:]
    gained = ~old & top
    lost = old & ~top
    keep = hits[:,:,:3].any(axis=-1) | old
    protected = keep | (four & (ranks[:,:,:3]==initial[:,:,None]).any(axis=-1))
    if (old&~protected).any():
        raise ValueError("preserved answer vanished")
    metrics = dict(first=float(top.mean()),four=float(four.mean()),reference=float(old.mean()),
                   gains=float(gained.mean()),losses=float(lost.mean()),
                   gained_if_wrong=safe_ratio(gained.sum(),(~old).sum()),
                   lost_if_correct=safe_ratio(lost.sum(),old.sum()),
                   hits=top.sum(1).tolist(),recovered=gained.sum(1).tolist(),
                   reverted=lost.sum(1).tolist(),initial_correct=old.sum(1).tolist(),
                   protected=float(protected.mean()),added=float((protected&~four).mean()),
                   removed=float((~protected&four).mean()),first_seed=float(top[0].mean()))
    stats = dict(first=top.mean(0),four=four.mean(0),losses=lost.mean(0),gains=gained.mean(0),
                 protected=protected.mean(0))
    if not np.allclose(stats["first"]-old.mean(0),stats["gains"]-stats["losses"],atol=1e-10):
        raise ValueError("net benefit accounting")
    return metrics,stats


def comparisons(stats):
    changes = {}
    for key in ("first","four","losses","gains"):
        changes["guard-plain:"+key] = stats["guard"][key]-stats["plain"][key]
    for other in FIXED:
        for key in ("first","four"):
            changes[f"guard-{other}:{key}"] = stats["guard"][key]-stats[other][key]
    for mode in ("centered","ridge","plain","guard"):
        changes[f"{mode}:keep"] = stats[mode]["protected"]-stats[mode]["four"]
    return changes


def score_domain(run,name,seed):
    raw,meta = load_results(run,name)
    truth,ranking = raw["truth"],raw["ranks"]
    initial = ranking[0,METHODS.index("initial"),:,:len(truth),0]
    stages = {}
    for phase,stage in enumerate(STAGES):
        rows,stats = {},{}
        for position,method in enumerate(METHODS):
            rows[method],stats[method] = compare(initial,ranking[phase,position,:,:len(truth)],truth)
        stages[stage] = rows
        if stage=="four":
            changes = comparisons(stats)
    rejection = {}
    if len(raw["missing"]):
        for pos,method in enumerate(METHODS):
            correct = ranking[2,pos,:,:len(truth),0]==truth
            per_seed = []
            for valid,gaps in zip(correct,raw["gap"][2,pos],strict=True):
                known = gaps[:len(truth)]
                absent = gaps[len(truth):]
                per_seed.append([auc(known[valid],absent),auc(known[valid],np.r_[absent,known[~valid]])])
            rejection[method] = np.mean(per_seed,0).tolist()
    values = np.stack(list(changes.values()))
    draws = sample(values,truth,seed)
    effects = {key:proof(delta,draws[:,pos]) for pos,(key,delta) in enumerate(changes.items())}
    payload = dict(count=len(truth),groups=len(set(truth)),unavailable=len(raw["missing"]),
                   writes=[sum(row["writes"]) for row in meta["history"]],
                   stages=stages,differences=effects,rejection=rejection)
    return payload,draws


def review(run):
    registered = json.loads((run/"lock.json").read_bytes())
    for path,expected in registered["sources"].items():
        if digest(BASE/path)!=expected:
            raise ValueError("registered code drift "+path)
    domains = {}
    samples = []
    for offset,name in enumerate((*PRIMARY,*PREVIOUS)):
        result,draws = score_domain(run,name,801957+offset)
        domains[name] = result
        if name in PRIMARY:
            samples.append(draws)
    aggregate = {}
    for method in METHODS:
        rows = [domains[name]["stages"]["four"][method] for name in PRIMARY]
        aggregate[method] = {key:float(np.mean([row[key] for row in rows])) for key in
                             ("first","four","gains","losses","protected","added","removed","first_seed")}
    draws = np.mean(samples,axis=0)
    differences = {}
    for pos,key in enumerate(domains[PRIMARY[0]]["differences"]):
        delta = np.array([domains[name]["differences"][key]["delta"] for name in PRIMARY])
        differences[key] = proof(delta,draws[:,pos])
    net = {mode:aggregate[mode]["first"]-aggregate["initial"]["first"] for mode in ("guard","plain")}
    tests = dict(fewer=bool(differences["guard-plain:losses"]["ci95"][1]<0),
                 noninferior=bool(differences["guard-plain:first"]["ci95"][0]>-.015),
                 worst=all(domains[name]["differences"]["guard-plain:first"]["delta"]>=-.03 for name in PRIMARY),
                 retained=net["plain"]>0 and net["guard"]>=.8*net["plain"])
    default = {method:bool(differences[f"guard-{method}:first"]["delta"]>=.01 and
                           differences[f"guard-{method}:first"]["ci95"][0]>0 and
                           differences[f"guard-{method}:four"]["delta"]>=0) for method in FIXED}
    return dict(domains=domains,aggregate=aggregate,differences=differences,net=net,
                tests=tests,stable=all(tests.values()),better=default,
                change_default=all(tests.values()) and all(default.values()))


def show(report):
    for name,result in report["domains"].items():
        print(name,result["count"],result["writes"])
        for mode in ("initial","centered","ridge","dual","plain","guard"):
            row = result["stages"]["four"][mode]
            print(mode,*[round(row[key]*100,2) for key in ("first","four","gains","losses")])
    print("equal domains, percent")
    for name,metrics in report["aggregate"].items():
        print(name, *[round(score*100,2) for score in metrics.values()])
    print("tests",report["tests"],"change_default",report["change_default"])
    for key in ("guard-plain:first","guard-plain:losses","guard-plain:gains","guard-plain:four"):
        print(key,report["differences"][key])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--run",type=Path,default=PANEL)
    arguments = parser.parse_args()
    report = review(arguments.run)
    saved = arguments.run/"metrics.json"
    if arguments.save:
        with saved.open("x",encoding="utf-8") as output:
            json.dump(report,output,ensure_ascii=False,indent=2,allow_nan=False)
    elif report!=json.loads(saved.read_bytes()):
        raise ValueError("metrics drift")
    show(report)
