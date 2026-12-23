"""Candidate-set ranking with a frozen candidate budget and a small neural network."""
from pathlib import Path

import numpy as np

from network import linear
from selective.reader import frozen, rank

HERE = Path(__file__).resolve().parent
RUN = HERE/"trained"
ARMS = ("adaptive", "blind", "balanced", "affine")
LAMBDA = (0., .01, .02, .04, .06, .08, .10, .12, .16, .20, .30, .50)
LIMIT = 64


def rerank(candidates, scores, limit=4):
    return np.take_along_axis(candidates, rank(scores, limit), axis=1)


def evidence(batch):
    chosen = rank(batch.new.equal, LIMIT)
    catalog = batch.book.now
    position = (np.arange(len(chosen))[:, None], chosen)
    fields = [value[position] for value in (batch.new.dense, batch.new.word, batch.old.dense, batch.old.word)]
    for values in (batch.new.dense_keys, batch.new.word_keys):
        fields.append(np.maximum.reduceat(values, catalog.starts, axis=1)[position])
        total = np.add.reduceat(values, catalog.starts, axis=1)
        fields.append(total[position]/catalog.sizes[chosen])
    for weights in (catalog.dc, catalog.wc):
        fields.append((np.add.reduceat(weights, catalog.starts)/catalog.sizes)[chosen])
        fields.append(weights[catalog.starts[chosen]])
    support = np.log(catalog.sizes.astype("f"))
    fields.extend((support[chosen], np.full(chosen.shape, support.mean(), "f"),
                   np.full(chosen.shape, np.log(len(support)), "f")))
    return chosen, np.stack(fields, axis=-1).astype("f")


class Reranker:
    def __init__(self, arrays, arm="adaptive"):
        self.arm = arm
        self.mean, self.scale = arrays["mean"], arrays["scale"]
        if arm not in ARMS or self.mean.shape != (15,) or self.scale.shape != (15,) or (self.scale <= 0).any():
            raise ValueError("invalid ranking model")
        self.layers = [(arrays[f"{arm}_{index}_weight"], arrays[f"{arm}_{index}_bias"])
                       for index in range(1 if arm == "affine" else 3)]
        if not all(np.isfinite(item).all() for pair in self.layers for item in pair):
            raise ValueError("non-finite model")

    @classmethod
    def load(cls, seed=1823, arm="adaptive", folder=RUN):
        with np.load(frozen(folder, f"reader-{seed}.npz"), allow_pickle=False) as checkpoint:
            return cls(checkpoint, arm)

    def __call__(self, values):
        hidden = (values-self.mean)/self.scale
        if self.arm == "blind":
            hidden[:, :, -3:] = 0
        for pair in self.layers[:-1]:
            hidden = linear(hidden, pair)
        return linear(hidden, self.layers[-1], False)[:, :, 0]

    def order(self, batch, limit=4):
        selected, values = evidence(batch)
        return rerank(selected, self(values), limit)
