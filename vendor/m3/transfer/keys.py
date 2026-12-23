"""Shared tokenization and an unbounded list of language keys per address."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from archive import tokens
from recall import tokenize_zh

SIZE = 32
CAP = SIZE*2-1


def text_key(text):
    return tuple(tokens(tokenize_zh(text))[:SIZE])


def features(words):
    return (*words,*zip(words,words[1:]))


class KeyStore:
    def __init__(self,groups):
        if not groups or not all(groups):
            raise ValueError("each address needs at least one key")
        self.count = len(groups)
        self.width = max(map(len,groups))
        self.valid = np.zeros((self.count,self.width),dtype=np.float32)
        self.frequency = {}
        self.keys = {}
        self.lengths = np.zeros_like(self.valid)
        self.totals = np.zeros(self.count,dtype="i")
        self.docs = {}
        posting = defaultdict(list)
        for owner,group in enumerate(groups):
            for offset,sequence in enumerate(group):
                row = owner*self.width+offset
                bag = Counter(features(sequence))
                self.docs[row] = bag
                self.valid[owner,offset] = 1.
                self.lengths[owner,offset] = sum(bag.values())
                self.totals[owner] += 1
                for term,value in bag.items():
                    posting[term].append((row,value))
        self.size = len(self.docs)
        for term,entries in posting.items():
            addresses,counts = np.array(entries,dtype="i").T
            self.keys[term] = (addresses.copy(),counts.copy())
            self.frequency[term] = np.log((self.size+1.)/(len(entries)+.5))
        self.unknown = np.log((self.size+1.)/.5)

    def batch(self,questions):
        grouped = [tuple(dict.fromkeys(features(item))) for item in questions]
        width = max(1,max(map(len,grouped)))
        terms = np.zeros((len(grouped),width,2),dtype="f")
        terms[:,:,0] = -1.
        matches = np.zeros((len(grouped),self.count*self.width,width),dtype=np.uint8)
        for row,words in enumerate(grouped):
            for col,term in enumerate(words):
                terms[row,col] = (self.frequency.get(term,self.unknown),float(isinstance(term,tuple)))
                if term in self.keys:
                    matches[row,self.keys[term][0],col]=1
        return terms,matches,np.log1p(self.lengths),self.valid


def layer(inputs,weights,name):
    return inputs@weights[name+".weight"].T+weights[name+".bias"]


def forward(batch,weights,attention=True,explain=False):
    terms,matches,lengths,mask=batch
    keep=(terms[:,:,0]>=0).astype("f")
    term=layer(np.tanh(layer(terms,weights,"word.0")),weights,"word.2")*keep[:,:,None]
    shared=matches.astype("f")@term
    question=np.broadcast_to(term.sum(1)[:,None,:],shared.shape)
    size=np.broadcast_to(np.log1p(keep.sum(1))[:,None,None],(*shared.shape[:2],1))
    document=np.broadcast_to(lengths.reshape(1,-1,1),size.shape)
    values=np.concatenate((shared,question,size,document),axis=2)
    hidden=np.tanh(layer(np.tanh(layer(values,weights,"key.0")),weights,"key.2"))
    hidden=hidden.reshape(len(terms),*mask.shape,-1)
    activations=layer(hidden,weights,"attention")[...,0]
    if not attention:
        activations*=0.
    activations+=(mask[None]-1)*1.e4
    scores=np.exp(activations-activations.max(2,keepdims=True))
    probabilities=scores/scores.sum(2,keepdims=True)
    pooled=(hidden*probabilities[...,None]).sum(2)
    output=layer(np.tanh(layer(pooled,weights,"read.0")),weights,"read.2")[...,0]
    if explain:
        return output,probabilities
    return output
