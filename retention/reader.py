"""Training changes the weights only. Inference is identical to C."""
from pathlib import Path

import numpy as np

from adaptive.reader import Reranker, rerank
from selective.reader import frozen, read_json

HERE = Path(__file__).resolve().parent
RUN = HERE/"trained"
GRID = (1, 2, 4, 8, 16, 32, 64, 128)


def model(seed=1823, weight=None, folder=RUN):
    if weight is None:
        choice = frozen(folder, "selection.json")
        weight = read_json(choice)["weight"]
    if weight not in GRID:
        raise ValueError("invalid training weight")
    name = f"bank-{seed}.npz"
    file = frozen(folder, name) if (folder/"complete.json").exists() else folder/name
    with np.load(file, allow_pickle=False) as source:
        data = dict(mean=source["mean"], scale=source["scale"])
        for layer in range(3):
            for field in ("weight", "bias"):
                tag = f"{layer}_{field}"
                data["adaptive_"+tag] = source[tag][GRID.index(weight)]
    return Reranker(data)


def pin(prior, predicted, support, tail=False):
    result = predicted.copy()
    fixed = support[prior] == 1
    for row in np.flatnonzero(fixed.any(1)):
        anchors = prior[row, fixed[row]]
        others = [item for item in predicted[row] if item not in anchors]
        remaining = prior.shape[1]-len(anchors)
        if tail:
            result[row] = [*others[:remaining], *anchors]
        else:
            result[row, fixed[row]] = anchors
            result[row, ~fixed[row]] = others[:remaining]
    return result
