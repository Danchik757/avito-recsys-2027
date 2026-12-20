import numpy as np

from rank_experiment import Slice


def position_from_order(query, order, size):
    counts = np.bincount(query, minlength=size)
    return np.arange(len(order)) - (counts.cumsum() - counts)[query[order]] + 1


def score_transform(d, score):
    order = np.lexsort((d.item, d.position, -score, d.query))
    ranks = np.empty(len(order), dtype=np.int16)
    ranks[order] = position_from_order(d.query, order, len(d.queries))
    maxima = np.full(len(d.queries), -np.inf)
    minima = np.full(len(d.queries), np.inf)
    np.maximum.at(maxima, d.query, score)
    np.minimum.at(minima, d.query, score)
    ranges = maxima[d.query] - minima[d.query]
    scaled = np.divide(score - minima[d.query], ranges,
                       out=np.zeros_like(score, dtype=np.float32), where=ranges > 0)
    return ranks, scaled


def build_union(results):
    first = results[0][0]
    for data, _ in results[1:]:
        if not (np.array_equal(data.queries, first.queries) and np.array_equal(data.ideal_count, first.ideal_count)):
            raise ValueError("Разные запросы или разметка на входах ансамбля")
    dtype = np.dtype([("query", np.int32), ("item", np.int64)])
    keys = [np.rec.fromarrays([data.query, data.item], dtype=dtype) for data, _ in results]
    offsets = np.cumsum([0, *(len(k) for k in keys)])
    unique, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    rel, new = np.zeros(len(unique), np.uint8), np.zeros(len(unique), np.uint8)
    prior = np.zeros(len(unique), dtype=np.float32)
    signals = []
    for index, (data, score) in enumerate(results):
        mapper = inverse[offsets[index]:offsets[index + 1]]
        rel[mapper] = data.y
        new[mapper] = data.new
        prior[mapper] += 1. / (60 + data.position.astype(float))
        rank, scaled = score_transform(data, score)
        signals.append((mapper, rank, scaled))
    query = unique["query"]
    items = unique["item"]
    order = np.lexsort((items, -prior, query))
    pos = np.empty(len(query), dtype=np.int16)
    pos[order] = position_from_order(query, order, len(first.queries))
    data = Slice(first.hour, first.queries, first.users, first.ideal_count,
                 query, items, pos, rel, new, np.empty((len(query), 0)))
    return data, signals


def apply_blend(data, signals, method, weights, rrf_constant=20):
    values = np.zeros(len(data.item), dtype=np.float32)
    for (positions, ranks, scaled), weight in zip(signals, weights, strict=True):
        score = 1. / (rrf_constant + ranks) if method == "rrf" else scaled
        values[positions] += weight * score
    return values
