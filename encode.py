"""Local, immutable text encoders. The scoring network never receives IDs or class names."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from sources import MODELS, CACHE, digest

PINS = {
    "en": ("e5.onnx", "7d9092cb25f2bd1c023b7e8d2aa459044a02030ac880e5a59fdaf27af69f1ded",
           "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
    "zh": ("zh.onnx", "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
           "zh-vocab.txt", "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"),
}


class Encoder:
    def __init__(self, lang, folder=MODELS, threads=4):
        os.environ.setdefault("RAYON_NUM_THREADS", "2")
        import onnxruntime as ort
        from tokenizers import BertWordPieceTokenizer
        model, weights, vocab, fingerprint = PINS[lang]
        if digest(Path(folder)/model) != weights or digest(Path(folder)/vocab) != fingerprint:
            raise ValueError("unexpected encoder asset")
        self.language = lang
        self.tokenizer = BertWordPieceTokenizer(str(Path(folder)/vocab), lowercase=True)
        self.tokenizer.enable_truncation(max_length=96)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(Path(folder)/model), options, providers=["CPUExecutionProvider"])
        self.names = {value.name for value in self.session.get_inputs()}

    def __call__(self, keys, batch=1):
        if not keys:
            raise ValueError("empty batch")
        prefix = "query: " if self.language == "en" else ""
        pieces = self.tokenizer.encode_batch([prefix+" ".join(key) for key in keys])
        order = np.argsort(list(map(len,pieces)), kind="stable")
        output = []
        for start in range(0, len(order), batch):
            rows = [pieces[pos].ids for pos in order[start:start+batch]]
            ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
            mask = np.zeros_like(ids)
            for index, row in enumerate(rows):
                ids[index,:len(row)] = row
                mask[index,:len(row)] = 1
            feed = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
            hidden = self.session.run(None, {key:feed[key] for key in self.names})[0]
            if hidden.ndim == 2:
                vectors = hidden
            elif self.language == "en":
                vectors = (hidden * mask.astype("f")[:,:,None]).sum(axis=1)
            else:
                vectors = hidden[:,0,:]
            output.append(vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1.e-8))
        result = np.concatenate(output)[np.argsort(order)].astype("f")
        if not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result,axis=1),1.,atol=1.e-5):
            raise ValueError("embedding failure")
        return result


def file_for(name):
    return CACHE/f"single-{name}.npz"


def questions(dataset):
    if dataset.name == "doc":
        from data import missing_docs
        absent, _ = missing_docs()
        return dataset.bank + absent
    return dataset.bank


def embeddings(dataset):
    path = file_for(dataset.name)
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if digest(path) != meta["file"] or meta["ordered"] != dataset.signature():
        raise ValueError("vector cache changed")
    with np.load(path,allow_pickle=False) as stored:
        return stored["vectors"]


def main():
    import onnxruntime as ort
    import tokenizers
    from data import LANGUAGE, load
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", choices=list(LANGUAGE),nargs="+")
    models = {}
    for name in parser.parse_args().sources:
        dataset = load(name)
        path = file_for(name)
        if path.exists():
            print("cached",name,embeddings(dataset).shape,flush=True)
            continue
        lang = LANGUAGE[name]
        if lang not in models:
            models[lang] = Encoder(lang)
        started = perf_counter()
        raw = questions(dataset)
        vectors = models[lang](raw)
        check = models[lang](raw[:40],batch=1)
        agreement = (vectors[:40]*check).sum(axis=1)
        if agreement.min() < .99999 or not np.array_equal(vectors[:40],check):
            raise ValueError("batch consistency")
        with path.open("xb") as destination:
            np.savez_compressed(destination,vectors=vectors)
        metadata = dict(ordered=dataset.signature(), file=digest(path), encoder=PINS[lang], shape=vectors.shape, batch=1,
                        seconds=perf_counter()-started, single_min=float(agreement.min()),
                        single_mean=float(agreement.mean()), ort=ort.__version__,
                        tokenizers=tokenizers.__version__, numpy=np.__version__)
        with path.with_suffix(".json").open("x",encoding="utf-8") as target:
            json.dump(metadata,target,indent=2,allow_nan=False)
        print(name,vectors.shape,metadata["seconds"],metadata["single_min"],flush=True)


if __name__ == "__main__":
    main()
