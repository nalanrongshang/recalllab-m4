"""Deterministic support histories. The query label never enters a network feature."""
from collections import defaultdict
import csv
import json

import numpy as np

from get_sets import CACHE,PINS,checksum,verify
from keys import text_key

NAMES=("clinc","banking","massive")
SEEDS=(1823,2593,3329)
HISTORIES=(1,2,5,17,0)


def raw(name,part):
    if name=="clinc":
        path=CACHE/"data_full.json"
        verify(path.name,path.read_bytes())
        return json.loads(path.read_bytes())[part]
    if name=="banking":
        path=CACHE/(part+".csv")
        verify(path.name,path.read_bytes())
        with path.open(encoding="utf8",newline="") as stream:
            return [(row["text"],row["category"]) for row in csv.DictReader(stream)]
    if name=="massive":
        if checksum(CACHE/"zh-CN.jsonl")!="992bf0bef3d678f08c27e514739bc851163e8f40f530bfb4d5970a2c24408ace":
            raise ValueError("MASSIVE digest changed")
        rows=(json.loads(line) for line in (CACHE/"zh-CN.jsonl").read_bytes().splitlines())
        return [(row["utt"],row["intent"]) for row in rows if row["partition"]==part]
    raise ValueError(name)


def distinct(name):
    labels=defaultdict(set)
    for text,category in raw(name,"train"):
        key=text_key(text)
        if key:
            labels[key].add(category)
    records=defaultdict(list)
    for key,assignments in labels.items():
        if len(assignments)==1:
            records[next(iter(assignments))].append(key)
    return [records[category] for category in sorted(records)],set(labels),sorted(records)


def testing(name):
    groups,seen,labels=distinct(name)
    if name!="clinc":
        seen=seen|distinct("clinc")[1]
    questions,goals,blocked=[],[],set()
    exclusion=defaultdict(int)
    for text,category in raw(name,"test"):
        key=text_key(text)
        if category not in labels or not key:
            exclusion["unknown"]+=1
        elif key in seen:
            exclusion["train"]+=1
        elif key in blocked:
            exclusion["duplicate"]+=1
        else:
            blocked.add(key)
            questions.append(key)
            goals.append(labels.index(category))
    if not all(groups) or not goals:
        raise ValueError("incomplete address set")
    return groups,questions,np.array(goals,dtype="i"),dict(exclusion)


def support(groups,seed,amount):
    random=np.random.default_rng([seed,4761])
    owners=random.permutation(len(groups))
    selected=[]
    for position,owner in enumerate(owners):
        keys=groups[owner]
        limit=amount or (5 if position%2==0 else 1)
        order=random.permutation(len(keys))[:limit]
        selected.append([keys[index] for index in order])
    return selected,owners


def episodes(groups,seed):
    generator=np.random.default_rng([seed,89473])
    for amount in HISTORIES[:4]*3:
        owners=generator.permutation(len(groups))
        keys,queries,targets=[],[],[]
        for position,owner in enumerate(owners):
            bank=groups[owner]
            order=generator.permutation(len(bank))
            if len(order)<amount+32:
                raise ValueError("insufficient distinct keys to train")
            keys.append([bank[index] for index in order[:amount]])
            queries.extend(bank[index] for index in order[amount:amount+32])
            targets.extend([position]*32)
        if {item for row in keys for item in row}&set(queries):
            raise ValueError("training support leak")
        rows=generator.permutation(len(queries))
        yield keys,[queries[index] for index in rows],np.asarray(targets,dtype="i")[rows]
