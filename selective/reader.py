"""A pair of immutable memory views, shared by replay and the local tool."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from history import grams, IncrementalBM25
from network import linear, parameters
from observe import unit
from sources import BASE, digest

HERE = Path(__file__).resolve().parent
RUN = HERE / "trained"
ARMS = ("linear", "scores", "gate")
COSTS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
MIX = (0, 10, 20, 30, 40, 50, 100)


def read_json(path):
    return json.loads(path.read_bytes())


def frozen(folder, name):
    file = folder / name
    if digest(file) != read_json(folder/"complete.json")[name]:
        raise ValueError("model drift: "+name)
    return file


def first_reader(name, seed):
    return parameters(frozen(BASE/"trained", f"readers-{seed}.npz"), name)


def rank(scores, limit=4):
    return np.argsort(-scores, axis=1, kind="stable")[:, :limit]


def promote(order, prior, protect):
    result = order.copy()
    valid = np.asarray(protect) & (prior != order[:, 0])
    slots = np.flatnonzero(valid)
    if len(slots):
        rows = order[slots]
        move = prior[slots, None]
        padded = np.concatenate((move, rows), axis=1)
        duplicate = np.cumsum(rows == move, axis=1)
        column = np.broadcast_to(np.arange(order.shape[1]), rows.shape).copy()
        column[:, 1:] += duplicate[:, :-1]
        result[slots] = np.take_along_axis(padded, column, axis=1)
    return result


@dataclass
class Scores:
    dense: np.ndarray
    word: np.ndarray
    equal: np.ndarray
    dense_keys: np.ndarray
    word_keys: np.ndarray


class Snapshot:
    """Only within-address cohesion is required. No global key-by-key Gram matrix."""
    def __init__(self, groups, vectors):
        self.sizes = np.array(list(map(len, groups)), dtype="i")
        if not len(groups) or min(self.sizes) < 1 or sum(self.sizes) != len(vectors):
            raise ValueError("missing key")
        self.starts = np.cumsum(self.sizes)-self.sizes
        self.owner = np.repeat(np.arange(len(groups)), self.sizes)
        self.anchor = np.arange(len(vectors)) == self.starts[self.owner]
        self.mean = vectors.mean(axis=0, keepdims=True)
        self.vectors = unit(vectors-self.mean)
        centers = np.add.reduceat(self.vectors, self.starts, axis=0)
        self.dmass = np.maximum(np.linalg.norm(centers, axis=1), 1.e-4)
        self.dc = np.einsum("ij,ij->i", self.vectors, centers[self.owner])/self.dmass[self.owner]
        reverse = defaultdict(list)
        for address, terms in enumerate(key for group in groups for key in group):
            for token, count in Counter(grams(terms)).items():
                reverse[token].append((address, count))
        self.other = np.log((len(vectors)+1.)/.5)
        self.postings = {}
        norms = np.zeros(len(vectors), dtype="f")
        for token, items in reverse.items():
            weight = np.log((len(vectors)+1.)/(len(items)+.5))
            indices, counts = np.array(items, dtype="i").T
            values = (counts*weight).astype("f")
            norms[indices] += values**2
            self.postings[token] = (weight, indices.copy(), values)
        norms = np.maximum(np.sqrt(norms), 1.e-7)
        local = np.zeros(len(vectors), "f")
        for _, indices, values in self.postings.values():
            values /= norms[indices]
            owners = self.owner[indices]
            if len(indices) == 1:
                local[indices] += values**2
            else:
                starts = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
                sums = np.add.reduceat(values, starts)
                local[indices] += values*np.repeat(sums, np.diff(np.r_[starts, len(indices)]))
        self.wmass = np.sqrt(np.maximum(np.add.reduceat(local, self.starts), 1.e-8))
        self.wc = local/self.wmass[self.owner]

    def score(self, queries, vectors):
        dense = np.einsum("qd,kd->qk", unit(vectors-self.mean), self.vectors, optimize=False)
        word = np.zeros_like(dense)
        for position, query in enumerate(queries):
            mass = 0.
            for token, count in Counter(grams(query)).items():
                entry = self.postings.get(token)
                value = np.float32((self.other if entry is None else entry[0])*count)
                mass += float(value)**2
                if entry is not None:
                    word[position, entry[1]] += entry[2]*value
            word[position] /= max(math.sqrt(mass), 1.e-7)
        semantic = np.add.reduceat(dense, self.starts, axis=1)/self.dmass
        lexical = np.add.reduceat(word, self.starts, axis=1)/self.wmass
        return Scores(semantic, lexical, (semantic+lexical)*.5, dense, word)


class Memory:
    def __init__(self, groups, vectors):
        self.groups = groups
        self.now = Snapshot(groups, vectors)
        self.old = self.now if len(groups) == len(vectors) else Snapshot(
            [group[:1] for group in groups], vectors[self.now.starts])
        self.bm = IncrementalBM25(groups)

    def compare(self, questions, vectors):
        latest = self.now.score(questions, vectors)
        prior = latest if self.old is self.now else self.old.score(questions, vectors)
        return Contrast(self, prior, latest)


def gap(scores):
    if scores.shape[1] < 2:
        return scores[:, 0]
    best = np.partition(scores, -2, axis=1)[:, -2:]
    return best[:, 1]-best[:, 0]


class Contrast:
    def __init__(self, book, prior, latest):
        self.book = book
        self.old, self.new = prior, latest
        self.prior, self.latest = prior.equal.argmax(1), latest.equal.argmax(1)
        self.conflict = self.prior != self.latest
        self.old_gap, self.new_gap = gap(prior.equal), gap(latest.equal)

    def mixed(self, percent):
        weight = percent*.01
        return self.old.equal*weight+self.new.equal*(1.-weight)

    def features(self):
        view = self.book.now
        rows = np.flatnonzero(self.conflict)
        pairs = np.stack([self.latest[rows], self.prior[rows]], axis=1)
        positions = (rows[:, None], pairs)
        basic = [self.old.equal[positions], self.new.equal[positions],
                 self.old_gap[rows, None], self.new_gap[rows, None]]
        values = [*basic]
        for matrix in (self.old.dense, self.old.word, self.new.dense, self.new.word):
            values.extend((matrix[positions], gap(matrix)[rows, None],
                           matrix[rows].max(1, keepdims=True)))
        values.append(np.log1p(view.sizes[pairs]))
        for scores, cohesion in ((self.new.dense_keys, view.dc), (self.new.word_keys, view.wc)):
            values.extend((scores[rows[:, None], view.starts[pairs]],
                           np.maximum.reduceat(scores, view.starts, axis=1)[positions],
                           np.add.reduceat(scores, view.starts, axis=1)[positions]/view.sizes[pairs],
                           cohesion[view.starts[pairs]],
                           (np.add.reduceat(cohesion, view.starts)/view.sizes)[pairs]))
        return np.concatenate(values, axis=1).astype("f")

    def plain(self, weights):
        view = self.book.now
        rows, keys = self.new.dense_keys.shape
        sizes = view.sizes.astype("f")
        results = []
        chunk = max(1, 180000//keys)
        for offset in range(0, rows, chunk):
            part = slice(offset, offset+chunk)
            data = np.empty((len(self.prior[part]), keys, 8), "f")
            data[:, :, 0] = view.anchor
            data[:, :, 1] = self.new.dense_keys[part]
            data[:, :, 2] = self.new.word_keys[part]
            data[:, :, 3] = view.dc
            data[:, :, 4] = view.wc
            data[:, :, 5] = self.new.dense[part][:, view.owner]
            data[:, :, 6] = self.new.word[part][:, view.owner]
            data[:, :, 7] = self.old.dense[part][:, view.owner]
            tokens = linear(linear(data, weights[0]), weights[1])
            totals = np.add.reduceat(tokens, view.starts, axis=1)
            packed = np.concatenate((totals/sizes[None, :, None], tokens[:, view.starts], totals), axis=2)
            final = linear(linear(packed, weights[2]), weights[3])
            results.append(linear(final, weights[4], False)[:, :, 0])
        return np.concatenate(results)

    def odds(self, features, agent):
        result = np.zeros(len(self.prior), "f")
        if self.conflict.any():
            scores = agent(features)
            result[self.conflict] = scores[:, 1]-scores[:, 0]
        return result


class Judge:
    """Uncalibrated logits (new correct, original correct, neither correct)."""
    def __init__(self, archive, arm="gate"):
        if arm not in ARMS:
            raise ValueError("unknown judge")
        self.mean, self.scale = archive["mean"], archive["scale"]
        self.width = 6 if arm == "scores" else len(self.mean)
        self.layers = [(archive[f"{arm}_{index}_weight"], archive[f"{arm}_{index}_bias"])
                       for index in range(1 if arm == "linear" else 3)]
        if not all(np.isfinite(item).all() for pair in self.layers for item in pair):
            raise ValueError("invalid weights")
        if self.layers[0][0].shape[0] != self.width or self.layers[-1][0].shape[1] != 3:
            raise ValueError("invalid network")

    def __call__(self, values):
        hidden = ((values-self.mean)/self.scale)[:, :self.width]
        for pair in self.layers[:-1]:
            hidden = linear(hidden, pair)
        return linear(hidden, self.layers[-1], False)

    @classmethod
    def load(cls, seed=1823, arm="gate", folder=RUN):
        with np.load(frozen(folder, f"judge-{seed}.npz"), allow_pickle=False) as archive:
            return cls(archive, arm)
