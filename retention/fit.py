"""Paired-trajectory objective sweep. All arms share architecture and order."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adaptive.fit import BATCH, EPOCHS, Packed, observations, update
from adaptive.reader import LIMIT, RUN as PRIOR, Reranker
from data import SEEDS
from retention.reader import GRID, HERE, RUN, model
from selective.reader import frozen, read_json
from selective.replay import write
from sources import digest
from train import Monitor, ResidentAdam, device


class Copies(nn.Module):
    def __init__(self, seed):
        super().__init__()
        original = Packed(seed)
        self.matrices = nn.ParameterList(
            nn.Parameter(weights[2:3].detach().repeat(len(GRID), 1, 1)) for weights in original.matrices)
        self.offsets = nn.ParameterList(
            nn.Parameter(offset[2:3].detach().repeat(len(GRID), 1, 1)) for offset in original.offsets)

    def forward(self, features):
        values = features.reshape(1, -1, 15).repeat(len(GRID), 1, 1)
        for index in range(2):
            values = torch.tanh(torch.bmm(values, self.matrices[index])+self.offsets[index])
        return torch.bmm(values, self.matrices[2]).reshape(len(GRID), -1, LIMIT)

    def export(self, mean, scale):
        result = dict(mean=mean, scale=scale)
        for index, weights in enumerate(self.matrices):
            result[f"{index}_weight"] = weights.detach().cpu().numpy()
            result[f"{index}_bias"] = (self.offsets[index].detach().cpu().numpy() if index < 2
                                       else np.zeros((len(GRID), 1, 1), "f"))
        return result


def weights_for(features, labels, balanced, mean, scale):
    target = labels.argmax(1)
    size = features[np.arange(len(features)), target, 12]*scale[12]+mean[12]
    protected = (np.abs(size) < 1.e-5) & (target < 4)
    multiplier = np.array(GRID, "f")[:, None]
    weights = balanced[None, :]*np.where(protected[None, :], multiplier, np.float32(1.))
    weights /= weights.mean(axis=1, keepdims=True, dtype="d")
    return weights, int(protected.sum())


def train(folder, seed, inputs, scheme, backend, hardware):
    features, labels, _, mean, scale = inputs
    network = Copies(seed).to(hardware)
    optimizer = ResidentAdam(network)
    random = np.random.default_rng([seed, 27977])
    monitor = Monitor(backend == "dml", interval=.4)
    monitor.start()
    start = time.perf_counter()
    losses = []
    try:
        for epoch in range(EPOCHS):
            order = random.permutation(len(features))
            values = torch.from_numpy(features[order]).to(hardware)
            targets = torch.from_numpy(labels[order]).to(hardware)
            weights = torch.from_numpy(scheme[:, order].copy()).to(hardware)
            batches = []
            for position in range(0, len(labels), BATCH):
                rows = slice(position, position+BATCH)
                batches.append(update(network, optimizer, values[rows], targets[rows], weights[:, rows]))
            losses.append(torch.stack(batches).mean(0).cpu().numpy().tolist())
            if epoch % 12 == 11:
                print(seed, epoch+1, round(time.perf_counter()-start, 1), flush=True)
            del values, targets, weights
        archive = network.export(mean, scale)
    finally:
        telemetry = monitor.finish()
    duration = time.perf_counter()-start
    with (folder/f"bank-{seed}.npz").open("xb") as out:
        np.savez_compressed(out, **archive)
    inputs_raw = features[:256]*scale+mean
    expected = network(torch.from_numpy(features[:256]).to(hardware)).detach().cpu().numpy()
    errors = []
    for index, multiplier in enumerate(GRID):
        result = model(seed, multiplier, folder)(inputs_raw)
        errors.append(float(np.max(abs(result-expected[index]))))
        np.testing.assert_allclose(result, expected[index], atol=8.e-5)
    original = Reranker.load(seed, "balanced")(inputs_raw)
    previous_error = float(np.max(abs(original-expected[0])))
    if not np.isfinite(losses).all():
        raise ValueError("invalid losses")
    write(folder/f"bank-{seed}.json", dict(seed=seed, seconds=duration, steps=optimizer.steps, losses=losses,
          export_errors=errors, prior_error=previous_error, telemetry=telemetry))
    print("export", seed, max(errors), "previous deviation", previous_error, flush=True)


def main(args):
    hardware, label = device(args.device)
    inputs, details = observations()
    for file in read_json(PRIOR/"complete.json"):
        frozen(PRIOR, file)
    if details != read_json(PRIOR/"lock.json")["data"]:
        raise ValueError("episode mismatch")
    weights, target_count = weights_for(*inputs)
    files = ("fit.py", "reader.py", "PROTOCOL.md", "../adaptive/fit.py", "../adaptive/trained/complete.json")
    lock = dict(sources={name: digest(HERE/name) for name in files}, grid=list(GRID), seed=list(SEEDS),
                rows=weights.shape[1], protected=target_count, backend=label, batch=BATCH, epochs=EPOCHS,
                observations=details["sha256"], torch=str(torch.__version__), numpy=np.__version__)
    folder = args.out
    folder.mkdir(exist_ok=False, parents=True)
    write(folder/"lock.json", lock)
    print("rows", weights.shape[1], "protected", target_count, flush=True)
    for seed in SEEDS:
        train(folder, seed, inputs, weights, args.device, hardware)
    write(folder/"fitted.json", {path.name: digest(path) for path in sorted(folder.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "dml", "cuda"), default="dml")
    parser.add_argument("--out", type=Path, default=RUN)
    main(parser.parse_args())
