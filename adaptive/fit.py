"""Packed candidate networks; identical nonlinear initialization and presentation order."""
import argparse
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn

from adaptive.episodes import CACHE, source_lock
from adaptive.reader import ARMS, HERE, LIMIT, RUN, Reranker
from data import SEEDS
from selective.reader import read_json
from selective.replay import write
from sources import digest
from train import Monitor, ResidentAdam, device

EPOCHS = 36
BATCH = 512


class Packed(nn.Module):
    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.matrices = nn.ParameterList()
        self.offsets = nn.ParameterList()
        for width, height in ((15, 32), (32, 16), (16, 1)):
            scale = width**-.5
            matrix = torch.empty(width, height).uniform_(-scale, scale, generator=generator)
            self.matrices.append(nn.Parameter(matrix[None].repeat(3, 1, 1)))
            if height > 1:
                bias = torch.empty(1, height).uniform_(-scale, scale, generator=generator)
                self.offsets.append(nn.Parameter(bias[None].repeat(3, 1, 1)))
        self.affine = nn.Parameter(torch.zeros(15, 1))
        mask = torch.ones(3, 1, 15)
        mask[1, :, -3:] = 0
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, features):
        inputs = features.reshape(-1, 15)
        hidden = inputs[None]*self.mask
        for index in range(2):
            hidden = torch.tanh(torch.bmm(hidden, self.matrices[index])+self.offsets[index])
        scores = torch.bmm(hidden, self.matrices[2]).reshape(3, -1, LIMIT)
        linear = (inputs@self.affine).reshape(1, -1, LIMIT)
        return torch.cat((scores, linear), dim=0)

    def export(self, mean, scale):
        result = dict(mean=mean, scale=scale)
        for slot, arm in enumerate(ARMS[:-1]):
            for layer, weights in enumerate(self.matrices):
                result[f"{arm}_{layer}_weight"] = weights[slot].detach().cpu().numpy().copy()
                bias = self.offsets[layer][slot].detach().cpu().numpy().copy() if layer < 2 else np.zeros(1, "f")
                result[f"{arm}_{layer}_bias"] = bias
        result["affine_0_weight"] = self.affine.detach().cpu().numpy().copy()
        result["affine_0_bias"] = np.zeros(1, "f")
        return result


def update(network, optimizer, data, targets, weights):
    network.zero_grad(set_to_none=True)
    scores = network(data)
    error = -(torch.log_softmax(scores, dim=2)*targets[None]).sum(2)
    losses = (error*weights).mean(1)
    losses.sum().backward()
    optimizer.step()
    return losses.detach()


def tensors(features, labels, weights, hardware):
    scheme = np.ones((4, len(weights)), "f")
    scheme[2] = weights
    return (torch.from_numpy(features).to(hardware), torch.from_numpy(labels).to(hardware),
            torch.from_numpy(scheme).to(hardware))


def parity(hardware):
    random = np.random.default_rng(8101)
    data = random.normal(size=(117, LIMIT, 15)).astype("f")
    labels = np.eye(LIMIT, dtype="f")[random.integers(LIMIT, size=len(data))]
    weights = random.uniform(.5, 2., size=len(data)).astype("f")
    cpu, gpu = Packed(17), Packed(17).to(hardware)
    cpu_opt, gpu_opt = ResidentAdam(cpu), ResidentAdam(gpu)
    first = tensors(data, labels, weights, "cpu")
    second = tensors(data, labels, weights, hardware)
    records = []
    for _ in range(3):
        left = update(cpu, cpu_opt, *first)
        right = update(gpu, gpu_opt, *second)
        before = torch.cat([part.grad.flatten() for part in cpu.parameters()]).numpy()
        after = torch.cat([part.grad.cpu().flatten() for part in gpu.parameters()]).numpy()
        check = [float(abs(left.numpy()-right.cpu().numpy()).max()),
                 float(np.linalg.norm(before-after)/np.linalg.norm(before)),
                 float(abs(cpu(first[0]).detach().numpy()-gpu(second[0]).detach().cpu().numpy()).max())]
        if not np.isfinite(check).all() or max(check) > .0003:
            raise ValueError("accelerator error "+repr(check))
        records.append(check)
    return records


def fit(source, hardware, seed, backend, mini=False):
    features, targets, weights, mean, scale = source
    model = Packed(seed).to(hardware)
    optimizer = ResidentAdam(model)
    generator = np.random.default_rng([seed, 27977])
    monitor = Monitor(backend == "dml", interval=.4)
    monitor.start()
    history = []
    start = time.perf_counter()
    try:
        for epoch in range(2 if mini else EPOCHS):
            order = generator.permutation(len(targets))
            matrix, labels, factors = tensors(features[order], targets[order], weights[order], hardware)
            losses = []
            for offset in range(0, len(order), BATCH):
                slots = slice(offset, offset+BATCH)
                losses.append(update(model, optimizer, matrix[slots], labels[slots], factors[:, slots]))
            history.append(torch.stack(losses).mean(0).cpu().numpy().tolist())
            if epoch % 12 == 11:
                print(seed, epoch+1, np.round(history[-1], 4), round(time.perf_counter()-start, 2), flush=True)
            del matrix, labels, factors
        archive = model.export(mean, scale)
    finally:
        telemetry = monitor.finish()
    duration = time.perf_counter()-start
    probe = features[:192]
    expected = model(torch.from_numpy(probe).to(hardware)).detach().cpu().numpy()
    errors = {}
    for index, arm in enumerate(ARMS):
        prediction = Reranker(archive, arm)(probe*scale+mean)
        errors[arm] = float(abs(prediction-expected[index]).max())
        np.testing.assert_allclose(prediction, expected[index], atol=8.e-5)
    return archive, dict(seed=seed, hardware=backend, seconds=duration, telemetry=telemetry,
                         steps=optimizer.steps, losses=history, export_error=errors)


def observations():
    details = read_json(CACHE.with_suffix(".json"))
    if source_lock() != details["source"] or digest(CACHE) != details["sha256"]:
        raise ValueError("training cache changed")
    with np.load(CACHE, allow_pickle=False) as data:
        values, labels, weights = data["features"], data["labels"], data["weights"]
    if values.shape != (len(labels), LIMIT, 15) or not np.isfinite(values).all():
        raise ValueError("wrong observations")
    flat = values.reshape(-1, 15)
    mean = flat.mean(0, dtype="d").astype("f")
    scale = np.maximum(flat.std(0, dtype="d").astype("f"), 1.e-4)
    values -= mean
    values /= scale
    return (values, np.eye(LIMIT, dtype="f")[labels], weights, mean, scale), details


def registry(details):
    return dict(sources={**details["source"]["sources"], "fit.py": digest(HERE/"fit.py"),
                         "../train.py": digest(HERE/"../train.py"), "../../neural.py": digest(HERE/"../../neural.py"),
                         "../../telemetry.py": digest(HERE/"../../telemetry.py")}, data=details,
                epochs=EPOCHS, batch=BATCH, budget=LIMIT, seeds=list(SEEDS), arms=list(ARMS))


def main(args):
    hardware, label = device(args.device)
    result = parity(hardware)
    print(label, "CPU check", result, flush=True)
    if args.check:
        return
    source, details = observations()
    lock = registry(details)
    folder = args.out
    folder.mkdir(exist_ok=False, parents=True)
    write(folder/"lock.json", lock)
    with warnings.catch_warnings(record=True) as notices:
        for seed in SEEDS:
            archive, summary = fit(source, hardware, seed, args.device)
            with (folder/f"reader-{seed}.npz").open("xb") as file:
                np.savez_compressed(file, **archive)
            write(folder/f"reader-{seed}.json", summary)
    checks = dict(device=label, loss_gradient_prediction=result, warnings=[str(item.message) for item in notices],
                  torch=str(torch.__version__), numpy=np.__version__)
    write(folder/"parity.json", checks)
    if registry(details) != read_json(folder/"lock.json"):
        raise ValueError("training inputs changed")
    write(folder/"complete.json", {file.name: digest(file) for file in sorted(folder.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", choices=("cpu", "dml", "cuda"), default="dml")
    parser.add_argument("--out", type=Path, default=RUN)
    main(parser.parse_args())
