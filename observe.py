"""Label-free cross-key observations and fixed readers. No access to test distributions."""
from collections import Counter, defaultdict

import numpy as np

from history import grams


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-7)


def tfidf(keys, queries):
    postings = defaultdict(list)
    for index, key in enumerate(keys):
        for token, count in Counter(grams(key)).items():
            postings[token].append((index, count))
    weights = {term: np.log((len(keys)+1.)/(.5+len(items))) for term,items in postings.items()}
    unknown = np.log((len(keys)+1.)/.5)
    norms = np.zeros(len(keys),"f")
    lookup = {}
    for term, items in postings.items():
        indices, freq = np.asarray(items,"i").T
        values = (weights[term]*freq).astype("f")
        norms[indices] += values**2
        lookup[term] = (indices,values)
    norms = np.maximum(np.sqrt(norms), 1.e-7)
    def dots(rows):
        output = np.zeros((len(rows),len(keys)),"f")
        for position,row in enumerate(rows):
            mass = 0.
            for term,count in Counter(grams(row)).items():
                value = np.float32(weights.get(term, unknown)*count)
                mass += float(value)**2
                if term in lookup:
                    indices, values = lookup[term]
                    output[position,indices] += value*values
            output[position] /= max(mass**.5,1.e-7)
        return output / norms
    return dots(queries),dots(keys)


def centre(matrix, query):
    center = matrix.mean(axis=0,keepdims=True)
    return unit(matrix-center), unit(query-center)


def proto(scores, kernel, starts):
    cross = np.add.reduceat(scores,starts,axis=1)
    summary = np.add.reduceat(kernel,starts,axis=1)
    mass = np.add.reduceat(summary,starts,axis=0).diagonal()
    scale = np.sqrt(np.maximum(mass,1.e-8))
    return cross/scale, summary/scale


def ridge(query, gram, features, starts):
    count = len(starts)
    total = len(gram)
    targets = np.zeros((total,count),"f")
    owner = np.repeat(np.arange(count), np.diff(np.r_[starts,total]))
    targets[np.arange(total),owner] = 1.
    if features is not None and features.shape[1] < total:
        design = features.T@features
        weights = np.linalg.solve(design+np.eye(len(design),dtype="f"),features.T@targets)
        return query@weights
    weights = np.linalg.solve(gram+np.eye(total,dtype="f"),targets)
    return query@weights


COLUMNS = ("anchor", "item_dense", "item_lex", "coh_dense", "coh_lex", "proto_dense", "proto_lex", "original")
HEADS = ("plain","guard","dense_only","lex_only")
FIXED = ("initial","centroid","centered","nearest","word","equal","ridge","dual")
MASKS = np.array([[1.,1.,1.,1.,1.,1.,1.,1.],
                  [1.,1.,1.,1.,1.,1.,1.,1.],
                  [1.,1.,0.,1.,0.,1.,0.,1.],
                  [1.,0.,1.,0.,1.,0.,1.,0.]],"f")


def observe(groups, queries, matrix, vectors, *, controls=True):
    sizes = np.array(list(map(len,groups)),dtype="i")
    if len(groups)<1 or sizes.min()<1 or sizes.sum()!=len(matrix) or len(queries)!=len(vectors):
        raise ValueError("memory shape mismatch")
    count = len(groups)
    starts = np.cumsum(sizes)-sizes
    positions = np.repeat(np.arange(count),sizes)
    rows = np.arange(len(matrix))
    offsets = rows-starts[positions]
    anchors, questions = centre(matrix[starts], vectors)
    original = questions@anchors.T
    keys = [key for group in groups for key in group]
    stable, current = centre(matrix,vectors)
    dense = current@stable.T
    dense_kernel = stable@stable.T
    lexical, word_kernel = tfidf(keys, queries)
    semantic, cohesion = proto(dense, dense_kernel, starts)
    word, inside = proto(lexical, word_kernel, starts)
    values = np.zeros((len(queries),count,int(sizes.max()),len(COLUMNS)),"f")
    values[:,positions,offsets,0] = (offsets==0).astype("f")
    values[:,positions,offsets,1] = dense
    values[:,positions,offsets,2] = lexical
    values[:,positions,offsets,3] = cohesion[rows,positions]
    values[:,positions,offsets,4] = inside[rows,positions]
    values[:,:,:,5] = semantic[:,:,None]
    values[:,:,:,6] = word[:,:,None]
    values[:,:,:,7] = original[:,:,None]
    valid = (np.arange(values.shape[2])[None,:] < sizes[:,None]).astype("f")
    baselines = {"initial":original}
    if controls:
        plain, _ = proto(vectors@matrix.T, matrix@matrix.T, starts)
        joint = .5*(dense_kernel+word_kernel)
        baselines.update(centroid=plain, centered=semantic, nearest=np.maximum.reduceat(dense,starts,axis=1),
                         word=word, equal=(word+semantic)*.5,
                         ridge=ridge(current if stable.shape[1]<len(stable) else dense,dense_kernel,stable,starts),
                         dual=ridge(.5*(dense+lexical),joint,None,starts))
    return values, valid, baselines


def inputs(groups,queries,lookup,all_vectors,*,controls=True):
    matrix = all_vectors[[lookup[item] for group in groups for item in group]]
    vectors = all_vectors[[lookup[item] for item in queries]]
    return observe(groups,queries,matrix,vectors,controls=controls)
