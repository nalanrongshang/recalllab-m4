"""Build a common correction stream, preserving the M3 ordinary ranking exactly."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np


def grams(key):
    return (*key, *zip(key,key[1:]))


def trace_id(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",",":")).encode("utf8")).hexdigest()


class IncrementalBM25:
    def __init__(self, addresses):
        self.documents = len(addresses)
        self.postings = defaultdict(Counter)
        self.lengths = np.zeros(self.documents,"f")
        for number, row in enumerate(addresses):
            for key in row:
                self.add(number, key)

    def add(self, address, key):
        postings = grams(key)
        for term in postings:
            self.postings[term][address] += 1
        self.lengths[address] += len(postings)

    def score(self, question):
        distribution = np.zeros(self.documents,"f")
        normal = .3 + .9 * self.lengths / max(self.lengths.mean(), 1.e-6)
        for term in dict.fromkeys(grams(question)):
            if term not in self.postings:
                continue
            row = self.postings[term]
            positions = np.fromiter(row.keys(), dtype="i")
            count = np.fromiter(row.values(), dtype="i")
            weight = np.log((self.documents+1.) / (len(positions)+.5))
            distribution[positions] += (weight*2.2*count/(count+normal[positions])).astype("f")
        return distribution

    def top(self, question, limit=4):
        scores = self.score(question)
        order = np.argsort(-scores, kind="stable")[:limit]
        return np.where(scores[order]>0, order, -1)


def stream(chosen, seed):
    random = np.random.default_rng([seed,37423])
    control = IncrementalBM25([row[:1] for row in chosen])
    log = []
    for turn in range(1,5):
        for position in random.permutation(len(chosen)):
            if len(chosen[position]) <= turn:
                continue
            question = chosen[position][turn]
            first = int(control.top(question,1)[0])
            log.append((turn,int(position),first))
            if first != position:
                control.add(int(position),question)
    return log


def apply(chosen, log, rounds, noise=0., seed=0):
    history = [row[:1] for row in chosen]
    feedback = [(turn,address) for turn,address,first in log if turn<=rounds and first!=address]
    generator = np.random.default_rng([seed,4559])
    corrupted = set(generator.permutation(len(feedback))[:round(noise*len(feedback))])
    for index,(turn,address) in enumerate(feedback):
        owner = address
        if index in corrupted:
            owner = (address+int(generator.integers(1,len(chosen))))%len(chosen)
        history[owner].append(chosen[address][turn])
    return history


def replay_summary(chosen, log):
    return dict(history=trace_id(chosen), actions=trace_id(log),
                prompts=[sum(turn==stage for turn,_,_ in log) for stage in range(1,5)],
                writes=[sum(turn==stage and address!=first for turn,address,first in log) for stage in range(1,5)])


def reproduce(dataset):
    from data import M3, SEEDS
    with np.load(M3/"transfer/replay"/(dataset.name+".npz"),allow_pickle=False) as original:
        np.testing.assert_array_equal(original["truth"],dataset.truth)
        for index,seed in enumerate(SEEDS):
            chosen, owners = dataset.history(seed)
            log = stream(chosen,seed)
            feedback = replay_summary(chosen,log)
            np.testing.assert_array_equal(original["corrections"][index],feedback["writes"])
            np.testing.assert_array_equal(original["prompts"][index],feedback["prompts"])
            for phase, rounds in enumerate((0,1,4)):
                baseline = IncrementalBM25(apply(chosen,log,rounds))
                order = np.stack([baseline.top(key) for key in dataset.queries])
                ranks = np.where(order==-1,-1,owners[order])
                np.testing.assert_array_equal(ranks,original["ranks"][phase,0,index])
            print(dataset.name,seed,feedback["writes"],"exact",flush=True)


if __name__ == "__main__":
    from data import REFERENCE, load
    for domain in REFERENCE:
        reproduce(load(domain))
