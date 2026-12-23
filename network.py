"""Pure NumPy inference for packed, permutation-invariant memory readers."""
from pathlib import Path
import numpy as np
from observe import HEADS, MASKS

DIMENSIONS = ((8,24), (24,16), (48,32), (32,16), (16,1))


def parameters(path, name):
    head = HEADS.index(name)
    weights = []
    with np.load(Path(path),allow_pickle=False) as archive:
        for layer,(width,height) in enumerate(DIMENSIONS):
            matrix = archive[f"weights.{layer}"][head]
            bias = archive[f"biases.{layer}"][head] if height>1 else np.zeros((1,height),"f")
            if matrix.shape!=(width,height) or bias.shape!=(1,height) or not (
                    np.isfinite(matrix).all() and np.isfinite(bias).all()):
                raise ValueError("inconsistent network")
            weights.append((matrix,bias))
    return weights


def linear(value,pair,activate=True):
    scores = value@pair[0]+pair[1]
    return np.tanh(scores) if activate else scores


def predict(values, valid, weights, name):
    mask = MASKS[HEADS.index(name)]
    sizes = valid.sum(axis=1)
    if np.any(sizes < 1) or not np.all(valid[:,0]==1):
        raise ValueError("all entries need a visible original")
    keys = linear(linear(values*mask,weights[0]),weights[1])
    total = (keys*valid[None,:,:,None]).sum(axis=2)
    summaries = np.concatenate((total/sizes[None,:,None],keys[:,:,0],total),axis=-1)
    final = linear(linear(summaries,weights[2]),weights[3])
    return linear(final,weights[4],False)[:,:,0]
