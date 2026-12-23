"""Positive-congruent loss vs ordinary loss on identical memory episodes."""
import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import torch
from torch import nn

from data import SEEDS, load, index_for, M3
from encode import file_for, embeddings
from history import stream, apply
from network import DIMENSIONS, predict, parameters
from observe import HEADS, MASKS, inputs
from sources import BASE, M3_ROOT, digest

sys.path.insert(1,str(BASE))
from neural import device
from telemetry import Monitor

RUN = BASE / "trained"
BATCH = 192
EPOCHS = 60
QUESTIONS = 16


def write(path,payload):
    with path.open("x",encoding="utf-8") as stream_out:
        json.dump(payload,stream_out,indent=2,allow_nan=False,ensure_ascii=False)


def registry():
    sources = ("PROTOCOL.md","train.py","data.py","encode.py","history.py","network.py","observe.py",
               "sources.py","telemetry.py","neural.py","vendor/m3/transfer/splits.py",
               "vendor/m3/transfer/keys.py","vendor/m3/transfer/get_sets.py","vendor/m3/recall.py",
               "vendor/m3/archive.py","vendor/m3/transfer/run/lock.json")
    return dict(sources={name:digest(BASE/name) for name in sources},
                train_data=digest(file_for("fit")), heads=list(HEADS), seeds=list(SEEDS),
                epochs=EPOCHS,queries_per_group=QUESTIONS,batch=BATCH)


class Packed(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        generator = torch.Generator().manual_seed(seed)
        for width,height in DIMENSIONS:
            radius = width**-.5
            matrix = torch.empty(width,height).uniform_(-radius,radius,generator=generator)
            bias = torch.empty(1,height).uniform_(-radius,radius,generator=generator)
            self.weights.append(nn.Parameter(matrix[None].repeat(len(HEADS),1,1)))
            if height>1:
                self.biases.append(nn.Parameter(bias[None].repeat(len(HEADS),1,1)))
        self.register_buffer("mask",torch.from_numpy(MASKS.copy())[:,None,:],persistent=False)

    def forward(self,rows,valid):
        groups,number = valid.shape
        hidden = rows.reshape(1,-1,rows.shape[-1])*self.mask
        hidden = torch.tanh(torch.bmm(hidden,self.weights[0])+self.biases[0])
        hidden = torch.tanh(torch.bmm(hidden,self.weights[1])+self.biases[1])
        keys = hidden.reshape(len(HEADS),rows.shape[0],groups,number,16)
        totals = (keys*valid[None,None,:,:,None]).sum(dim=3)
        mean = totals/valid.sum(1)[None,None,:,None]
        pooled = torch.cat((mean,keys[:,:,:,0,:],totals),dim=-1).reshape(len(HEADS),-1,48)
        hidden = torch.tanh(torch.bmm(pooled,self.weights[2])+self.biases[2])
        hidden = torch.tanh(torch.bmm(hidden,self.weights[3])+self.biases[3])
        logits = torch.bmm(hidden,self.weights[4])
        return logits.reshape(len(HEADS),rows.shape[0],groups)


class ResidentAdam:
    def __init__(self, model):
        self.parameters = list(model.parameters())
        self.first = [torch.zeros_like(item) for item in self.parameters]
        self.second = [torch.zeros_like(item) for item in self.parameters]
        self.steps = 0

    @torch.no_grad()
    def step(self):
        self.steps += 1
        rate = .003/(1-.9**self.steps)
        scale = (1-.999**self.steps)**-.5
        for variable,momentum,variance in zip(self.parameters,self.first,self.second,strict=True):
            momentum.mul_(.9).add_(variable.grad,alpha=.1)
            variance.mul_(.999).addcmul_(variable.grad,variable.grad,value=.001)
            variable.addcdiv_(momentum,variance.sqrt().mul_(scale).add_(1.e-8),value=-rate)


def episode(dataset,index,matrix,seed,epoch):
    generator = np.random.default_rng([seed,epoch,82943])
    support,queries,labels = [],[],[]
    for address,owner in enumerate(generator.permutation(len(dataset.groups))):
        keys = dataset.groups[owner]
        order = generator.permutation(len(keys))
        support.append([keys[item] for item in order[:5]])
        queries.extend(keys[item] for item in order[5:5+QUESTIONS])
        labels.extend([address]*QUESTIONS)
    mode = epoch%6
    if mode==0:
        groups = [keys[:1] for keys in support]
    elif mode==1:
        groups = support
    elif mode in (2,3):
        groups = [keys[:int(generator.integers(1,6))] for keys in support]
    else:
        log = stream(support,seed+349*epoch)
        groups = apply(support,log,4 if mode==4 else 1)
    order = generator.permutation(len(queries))
    mixed = [queries[position] for position in order]
    if set(mixed) & {entry for row in groups for entry in row}:
        raise ValueError("support leaks into train queries")
    target = np.asarray(labels,"i")[order]
    raw,valid,base = inputs(groups,mixed,index,matrix,controls=False)
    initial = base["initial"].argmax(axis=1)==target
    weights = np.ones((len(HEADS),len(target)),"f")
    weights[HEADS.index("guard")] += 3.*initial
    targets = np.eye(len(groups),dtype="f")[target]
    return raw,valid,targets,weights


def update(model,optimizer,rows,valid,truth,multipliers):
    model.zero_grad(set_to_none=True)
    scores = model(rows,valid)
    probabilities = (torch.softmax(scores,dim=-1)*truth[None]).sum(-1)
    losses = -((probabilities+1.e-20).log()*multipliers).sum(1)/multipliers.sum(1)
    losses.sum().backward()
    optimizer.step()
    return losses.detach()


def to_device(raw,hardware):
    return [torch.from_numpy(item).to(hardware) for item in raw]


def validate(hardware,label):
    sample = load("fit")
    episodes = [episode(sample,index_for(sample),embeddings(sample),SEEDS[0],number) for number in (0,1,4)]
    cpu, deployed = Packed(SEEDS[0]), Packed(SEEDS[0]).to(hardware)
    first = torch.optim.Adam(cpu.parameters(),lr=.003,foreach=False)
    second = ResidentAdam(deployed)
    errors = []
    with warnings.catch_warnings(record=True) as issues:
        warnings.simplefilter("once")
        for raw,valid,truth,importance in episodes:
            chunk = (raw[:BATCH],valid,truth[:BATCH],importance[:,:BATCH].copy())
            batch = to_device(chunk,hardware)
            reference = to_device(chunk,torch.device("cpu"))
            before = cpu(*reference[:2]).detach().numpy()
            if not errors:
                np.testing.assert_array_equal(before[0],before[1])
            cpu_loss = update(cpu,first,*reference)
            gpu_loss = update(deployed,second,*batch)
            grad = [np.concatenate([item.grad.detach().cpu().numpy().ravel() for item in model.parameters()])
                    for model in (cpu,deployed)]
            delta = [float(abs(cpu_loss.numpy()-gpu_loss.cpu().numpy()).max()),
                     float(np.linalg.norm(grad[0]-grad[1])/np.linalg.norm(grad[0])),
                     float(abs(cpu(*reference[:2]).detach().numpy()-deployed(*batch[:2]).detach().cpu().numpy()).max())]
            errors.append(delta)
    result = dict(hardware=label,loss_gradient_prediction=errors,warnings=[str(row.message) for row in issues])
    print(result,flush=True)
    if issues or not np.isfinite(errors).all() or np.max(errors)>.002:
        raise ValueError("backend mismatch")
    return result


def train(run,hardware,label,backend):
    if json.loads((run/"lock.json").read_bytes())!=registry():
        raise ValueError("registered training inputs changed")
    dataset = load("fit")
    bank,emb = index_for(dataset),embeddings(dataset)
    for seed in SEEDS:
        model = Packed(seed).to(hardware)
        opt = ResidentAdam(model)
        monitor = Monitor(backend=="dml")
        monitor.start()
        start = time.perf_counter()
        curves = []
        encode_seconds = 0.
        try:
            with warnings.catch_warnings(record=True) as issues:
                warnings.simplefilter("once")
                for epoch in range(EPOCHS):
                    mark = time.perf_counter()
                    content = episode(dataset,bank,emb,seed,epoch)
                    encode_seconds += time.perf_counter()-mark
                    rows, valid, truth, weights = to_device(content,hardware)
                    scores = []
                    for position in range(0,len(rows),BATCH):
                        batch = slice(position,position+BATCH)
                        scores.append(update(model,opt,rows[batch],valid,truth[batch],weights[:,batch]))
                    curve = torch.stack(scores).mean(dim=0).cpu().numpy()
                    curves.append(curve.tolist())
                    if (epoch+1)%6==0:
                        print(seed,epoch+1,"mean losses",np.round(np.mean(curves[-6:],axis=0),4),
                              "s",round(time.perf_counter()-start,2),flush=True)
        finally:
            usage = monitor.finish()
        elapsed = time.perf_counter()-start
        if issues or not np.isfinite(curves).all() or len(curves)!=EPOCHS:
            raise ValueError("invalid result or backend warnings "+str([str(row.message) for row in issues]))
        path = run / f"readers-{seed}.npz"
        model = model.cpu()
        with path.open("xb") as target:
            np.savez_compressed(target,**{key:value.numpy() for key,value in model.state_dict().items()})
        probe = content[0][:24]
        expected = model(*to_device((probe,content[1]),"cpu")).detach().numpy()
        differences = []
        for slot,name in enumerate(HEADS):
            calculated = predict(probe,content[1],parameters(path,name),name)
            np.testing.assert_allclose(expected[slot],calculated,atol=1.e-4,rtol=1.e-5)
            differences.append(float(np.max(abs(expected[slot]-calculated))))
        write(path.with_suffix(".json"),dict(seed=seed,seconds=elapsed,input_seconds=encode_seconds,
              losses=curves,hardware=label,torch=torch.__version__,steps=opt.steps,
              parameters=sum(value.numel() for value in model.parameters())//len(HEADS),
              queries=EPOCHS*QUESTIONS*len(dataset.groups),engine=usage,max_gap=differences,sha256=digest(path)))
        print("finished",seed,elapsed,"GPU",usage.get("mean_pct"),"max_gap",max(differences),flush=True)
    write(run/"complete.json",{path.name:digest(path) for path in sorted(run.iterdir())})


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("check","train"))
    parser.add_argument("--device",choices=("cpu","dml","cuda"),default="dml")
    parser.add_argument("--out",type=Path,default=RUN)
    args = parser.parse_args()
    hardware,label = device(args.device)
    if args.command=="check":
        validate(hardware,label)
        return
    if args.out.exists():
        raise FileExistsError("choose a new result directory")
    report = validate(hardware,label)
    args.out.mkdir(exist_ok=False,parents=True)
    write(args.out/"check.json",report)
    write(args.out/"lock.json",registry())
    train(args.out,hardware,label,args.device)


if __name__=="__main__":
    main()
