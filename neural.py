"""Neural transition and policy. This file does not depend on the task engine."""
import os
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
from torch import nn


@dataclass(frozen=True)
class Shape:
    chars: int
    model: str = "write"
    width: int = 128
    depth: int = 8
    hidden: int = 64


def normalize(vector):
    return vector / torch.sqrt((vector*vector).sum(-1, keepdim=True)+1e-6)


def mlp(inputs,hidden,outputs):
    return nn.Sequential(nn.Linear(inputs,hidden),nn.Tanh(),nn.Linear(hidden,outputs))


class Policy(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.encoder = nn.Linear(spec.chars, spec.width, bias=False)
        nn.init.normal_(self.encoder.weight,0.,1.0/spec.width**0.5)

    def encode(self, counts):
        return normalize(self.encoder(counts))

    def forward(self, counts, actions):
        embeddings = self.encode(counts)
        nh = actions.shape[1]
        memory = self.ingest(embeddings[:,:nh], actions)
        return self.predict(memory, embeddings[:,nh:])

    def ingest(self, history, actions, state=None):
        for step in range(actions.size(1)):
            state = self.update(state,history[:,step],actions[:,step])
        return state


class Matrix(Policy):
    """Persistent fixed-size matrix; the transition MLP predicts signed increments."""
    def __init__(self,spec):
        super().__init__(spec)
        self.transition=mlp(spec.depth+3,spec.hidden,spec.depth)
        self.readout=mlp(spec.depth,spec.hidden,3)

    def update(self,state,key,receipt):
        if state is None:
            state=key.new_zeros(key.size(0),self.spec.width,self.spec.depth)
        previous=(state*key.unsqueeze(-1)).sum(1)
        if self.spec.model=="blind":
            previous=previous*0.
        delta=self.transition(torch.cat((previous,receipt),dim=1))
        return state + key.unsqueeze(-1)*delta.unsqueeze(1)

    def predict(self,state,queries):
        local=torch.bmm(queries,state)
        return self.readout(local)


class Recurrent(Policy):
    def __init__(self,spec):
        super().__init__(spec)
        self.incoming=nn.Linear(spec.width+3,spec.width*3)
        self.recurrent=nn.Linear(spec.width,spec.width*3)
        self.readout=mlp(spec.width*3,spec.hidden,3)

    def update(self,state,key,receipt):
        if state is None:
            state=torch.zeros_like(key)
        reset,update,candidate=self.incoming(torch.cat((key,receipt),1)).chunk(3,dim=1)
        reset_h,update_h,candidate_h=self.recurrent(state).chunk(3,dim=1)
        gate=torch.sigmoid(update+update_h)
        proposed=torch.tanh(candidate+torch.sigmoid(reset+reset_h)*candidate_h)
        return gate*state+(1.-gate)*proposed

    def predict(self,state,queries):
        shared=state.unsqueeze(1)+queries*0.
        return self.readout(torch.cat((queries,shared,queries*shared),dim=-1))


class FullLog(Policy):
    """Unbounded learned cross-attention over all observations with learned time bias."""
    def __init__(self,spec):
        super().__init__(spec)
        self.scorer=mlp(2,spec.hidden,1)
        self.value=mlp(3,spec.hidden,spec.depth)
        self.readout=mlp(spec.depth+1,spec.hidden,3)

    def update(self,state,key,receipt):
        incoming=torch.cat((key,receipt),dim=-1).unsqueeze(1)
        return incoming if state is None else torch.cat((state,incoming),dim=1)

    def ingest(self,history,actions,state=None):
        incoming=torch.cat((history,actions),dim=-1)
        return incoming if state is None else torch.cat((state,incoming),dim=1)

    def predict(self,state,queries):
        positions=torch.linspace(-1.,0.,state.size(1),dtype=queries.dtype).to(queries.device)
        sim=torch.bmm(queries,state[:,:,:-3].transpose(1,2))
        features=torch.stack((sim,sim*0.+positions[None,None,:]),-1)
        strength=self.scorer(features).squeeze(-1)
        weights=torch.softmax(strength,dim=2)
        selected=torch.bmm(weights,self.value(state[:,:,-3:]))
        concentration=(weights*sim).sum(2,keepdim=True)
        return self.readout(torch.cat((selected,concentration),dim=-1))


def create(spec,seed):
    torch.manual_seed(seed)
    constructors=dict(write=Matrix,blind=Matrix,gru=Recurrent,attention=FullLog)
    return constructors[spec.model](spec)


def save(net,path):
    weights = {name: value.detach().cpu().numpy() for name,value in net.state_dict().items()}
    assert all(np.isfinite(value).all() for value in weights.values())
    np.savez_compressed(path,configuration=json.dumps(asdict(net.spec)),**weights)


def restore(path):
    with np.load(Path(path),allow_pickle=False) as arrays:
        model=create(Shape(**json.loads(str(arrays["configuration"]))),0)
        model.load_state_dict({key:torch.from_numpy(arrays[key]) for key in arrays if key!="configuration"},strict=True)
    return model.eval()


def device(backend):
    if backend=="dml":
        import torch_directml
        if not torch_directml.device_count():
            raise RuntimeError("No DirectML device found")
        return torch_directml.device(0),torch_directml.device_name(0).rstrip(chr(0))
    if backend=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device found")
        return torch.device("cuda"),torch.cuda.get_device_name()
    if backend!="cpu":raise ValueError(backend)
    return torch.device("cpu"),"CPU"


def learned_loss(estimated,chosen,paid):
    return (((estimated*chosen).sum(-1)-paid)**2).mean()
