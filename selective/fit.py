"""Conflict training from independent support/query episodes; no external ranking here."""
import argparse
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn

from data import SEEDS, index_for, load
from encode import embeddings, file_for
from history import apply, stream
from selective.reader import ARMS, HERE, MIX, RUN, Judge, Memory, read_json
from sources import BASE, digest
from train import Monitor, ResidentAdam, device, write

REPEATS = 96
PER_ENTRY = 16
EPOCHS = 40
BATCH = 2048


def registry():
    for name, expected in read_json(BASE/"trained/lock.json")["sources"].items():
        if digest(BASE/name) != expected:
            raise ValueError("previous code drift: "+name)
    return dict(sources={name: digest(HERE/name) for name in
                         ("PROTOCOL.md", "fit.py", "reader.py", "sets.py", "public.py", "../trained/lock.json")},
                cache={name: digest(file_for(name)) for name in ("fit", "dev")},
                seeds=list(SEEDS), repeats=REPEATS, per_entry=PER_ENTRY, epochs=EPOCHS, batch=BATCH)


def observe(groups, queries, mapping, vectors):
    keys = vectors[[mapping[item] for group in groups for item in group]]
    bank = Memory(groups, keys)
    inputs = vectors[[mapping[item] for item in queries]]
    return bank.compare(queries, inputs)


def generate(dataset, matrix, seed, repeats):
    lookup = index_for(dataset)
    features, labels = [], []
    distinct = set()
    count = 0
    for epoch in range(repeats):
        rng = np.random.default_rng([seed, epoch, 41717])
        size = (30, 120)[epoch % 2]
        support, questions, truth = [], [], []
        for address, owner in enumerate(rng.permutation(len(dataset.groups))[:size]):
            group = dataset.groups[owner]
            order = rng.permutation(len(group))
            amount = (5 if epoch % 4 < 2 else int(rng.integers(1, 6)))
            support.append([group[pos] for pos in order[:amount]])
            questions.extend(group[pos] for pos in order[5:5+PER_ENTRY])
            truth.extend([address]*PER_ENTRY)
        if {item for group in support for item in group} & set(questions):
            raise ValueError("within-episode leak")
        log = stream(support, seed+epoch*11497)
        groups = apply(support, log, 4)
        batch = observe(groups, questions, lookup, matrix)
        count += len(questions)
        rows = np.flatnonzero(batch.conflict)
        distinct.update(questions[pos] for pos in rows)
        states = np.where(batch.latest == truth, 0, np.where(batch.prior == truth, 1, 2))
        features.append(batch.features())
        labels.append(states[rows])
    data = np.concatenate(features)
    targets = np.concatenate(labels)
    if data.shape != (len(targets), 44) or not np.isfinite(data).all():
        raise ValueError("invalid observations")
    return data, targets, dict(exposures=count, conflicts=len(data), unique_conflict_queries=len(distinct),
                               labels=np.bincount(targets, minlength=3).tolist())


def development():
    dev = load("dev")
    lookup, matrix = index_for(dev), embeddings(dev)
    for seed in SEEDS:
        selected, owners = dev.history(seed)
        groups = apply(selected, stream(selected, seed), 4)
        batch = observe(groups, dev.queries, lookup, matrix)
        yield batch, np.argsort(owners)[dev.truth]


def utility(batch, truth, prediction):
    valid = prediction == truth
    prior = batch.prior == truth
    return [float(valid.mean()), float((prior & ~valid).mean()), float((valid & ~prior).mean()),
            float(valid.mean() - .5*(prior & ~valid).mean())]


def validate(dev, models):
    mixes = {percent: np.mean([utility(batch, truth, batch.mixed(percent).argmax(1))
                              for batch, truth in dev], 0).tolist() for percent in MIX}
    selected = max(MIX, key=lambda percent: mixes[percent][-1])
    stats = {}
    for arm in ARMS:
        stats[arm] = []
        for (batch, truth), archive in zip(dev, models, strict=True):
            odds = batch.odds(batch.features(), Judge(archive, arm))
            prediction = np.where(batch.conflict & (odds + math.log(1.5) > 0), batch.prior, batch.latest)
            stats[arm].append(utility(batch, truth, prediction))
    return dict(variables=["first", "losses", "gains", "utility"], mixtures=mixes, selected=selected,
                judges=stats)


class Models(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.linear = nn.Linear(44, 3)
        self.scores = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 3))
        self.gate = nn.Sequential(nn.Linear(44, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, rows):
        return torch.stack([self.linear(rows), self.scores(rows[:, :6].contiguous()), self.gate(rows)])

    def export(self, mean, scale):
        arrays = dict(mean=mean, scale=scale)
        for name in ARMS:
            module = getattr(self, name)
            layers = [module] if name == "linear" else [module[index] for index in (0, 2, 4)]
            for index, layer in enumerate(layers):
                arrays[f"{name}_{index}_weight"] = layer.weight.detach().cpu().numpy().T.copy()
                arrays[f"{name}_{index}_bias"] = layer.bias.detach().cpu().numpy().copy()
        return arrays


def update(model, optimizer, matrix, labels):
    model.zero_grad(set_to_none=True)
    prediction = model(matrix)
    loss = -(torch.log_softmax(prediction, dim=2)*labels[None]).sum(dim=2).mean(dim=1)
    loss.sum().backward()
    optimizer.step()
    return loss.detach()


def parity(hardware):
    source = np.random.default_rng(73)
    values = torch.tensor(source.normal(size=(BATCH, 44)), dtype=torch.float32)
    labels = torch.from_numpy(np.eye(3, dtype="f")[source.integers(3, size=BATCH)])
    reference, test = Models(1301), Models(1301).to(hardware)
    optimizers = ResidentAdam(reference), ResidentAdam(test)
    records = []
    for _ in range(3):
        left = update(reference, optimizers[0], values, labels)
        right = update(test, optimizers[1], values.to(hardware), labels.to(hardware))
        first = torch.cat([part.grad.flatten() for part in reference.parameters()]).numpy()
        second = torch.cat([part.grad.cpu().flatten() for part in test.parameters()]).numpy()
        summary = [float(np.max(abs(left.numpy()-right.cpu().numpy()))),
                   float(np.linalg.norm(first-second)/np.linalg.norm(first)),
                   float(np.max(abs(reference(values).detach().numpy()-test(values.to(hardware)).detach().cpu().numpy())))]
        if not np.isfinite(summary).all() or max(summary) > .0002:
            raise ValueError(f"accelerator deviation: {summary}")
        records.append(summary)
    return records


def fit(seed, dataset, matrix, hardware, label, backend, mini=False):
    start = time.perf_counter()
    data, truth, stats = generate(dataset, matrix, seed, 6 if mini else REPEATS)
    mean = data.mean(0, dtype="d").astype("f")
    scale = np.maximum(data.std(0, dtype="d").astype("f"), 1.e-4)
    normalized = (data-mean)/scale
    targets = np.eye(3, dtype="f")[truth]
    rng = np.random.default_rng([seed, 8173])
    model = Models(seed).to(hardware)
    optimizer = ResidentAdam(model)
    setup = time.perf_counter()-start
    monitor = Monitor(backend == "dml", interval=.2)
    monitor.start()
    losses = []
    started = time.perf_counter()
    try:
        for _ in range(3 if mini else EPOCHS):
            order = rng.permutation(len(truth))
            inputs = torch.from_numpy(normalized[order]).to(hardware)
            expected = torch.from_numpy(targets[order]).to(hardware)
            history = []
            for offset in range(0, len(truth), BATCH):
                rows = slice(offset, offset+BATCH)
                history.append(update(model, optimizer, inputs[rows], expected[rows]))
            losses.append(torch.stack(history).mean(dim=0).cpu().numpy().tolist())
        arrays = model.export(mean, scale)
    finally:
        telemetry = monitor.finish()
    duration = time.perf_counter()-started
    probe = model(torch.from_numpy(normalized[:2048]).to(hardware)).detach().cpu().numpy()
    errors = {}
    parameters = {}
    for index, arm in enumerate(ARMS):
        prediction = Judge(arrays, arm)(data[:2048])
        errors[arm] = float(abs(probe[index]-prediction).max())
        parameters[arm] = sum(value.size for key, value in arrays.items() if key.startswith(arm+"_"))
        np.testing.assert_allclose(prediction, probe[index], atol=5.e-5)
    if not np.isfinite(losses).all():
        raise ValueError("invalid loss")
    return arrays, dict(seed=seed, inputs=stats, prepare_seconds=setup, train_seconds=duration,
                        backend=backend, hardware=label, torch=str(torch.__version__), numpy=np.__version__,
                        parameters=parameters, steps=optimizer.steps, loss_by_epoch=losses,
                        export_error=errors, telemetry=telemetry)


def main(args):
    hardware, label = device(args.device)
    dataset = load("fit")
    matrix = embeddings(dataset)
    if args.check:
        print("device", label, parity(hardware))
        _, summary = fit(SEEDS[0], dataset, matrix, hardware, label, args.device, True)
        print(summary["inputs"], summary["export_error"], summary["parameters"])
        return
    folder = args.out
    folder.mkdir(exist_ok=False, parents=True)
    write(folder/"lock.json", registry())
    models = []
    with warnings.catch_warnings(record=True) as notices:
        write(folder/"parity.json", dict(device=label, loss_gradient_prediction=parity(hardware)))
        for seed in SEEDS:
            arrays, stats = fit(seed, dataset, matrix, hardware, label, args.device)
            with (folder/f"judge-{seed}.npz").open("xb") as out:
                np.savez_compressed(out, **arrays)
            models.append(arrays)
            write(folder/f"judge-{seed}.json", stats)
            print(seed, stats["inputs"], round(stats["prepare_seconds"], 1), round(stats["train_seconds"], 1),
                  stats["loss_by_epoch"][-1], flush=True)
        validation = validate(list(development()), models)
    validation["warnings"] = [str(item.message) for item in notices]
    write(folder/"dev.json", validation)
    if registry() != read_json(folder/"lock.json"):
        raise ValueError("training inputs changed")
    write(folder/"complete.json", {file.name: digest(file) for file in sorted(folder.iterdir())})
    print("selected fixed mix", validation["selected"], "validation", {
          name: np.round(np.mean(values, 0), 4).tolist() for name, values in validation["judges"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", choices=("cpu", "dml", "cuda"), default="dml")
    parser.add_argument("--out", type=Path, default=RUN)
    main(parser.parse_args())
