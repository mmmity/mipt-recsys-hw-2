from typing import NamedTuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


class Observations(NamedTuple):
    group: np.ndarray
    pair: np.ndarray
    label: np.ndarray


def observations(splits, history, filtered, part, batch=256):
    if part not in ("train", "valid"):
        raise ValueError(part)
    users = list(splits.values())
    lookup = np.full((batch, history.shape[1]), -1, dtype=np.int8)
    chunks = []
    for start in range(0, len(users), batch):
        block = users[start:start + batch]
        lookup.fill(-1)
        for u, split in enumerate(block):
            ratings = getattr(split, part)
            lookup[u, ratings["item"]] = ratings["rating"]

        ptr = history.indptr[start:start + len(block) + 1]
        anchors = history.indices[ptr[0]:ptr[-1]]
        owners = np.repeat(np.arange(len(block)), np.diff(ptr))
        begins = filtered.indptr[anchors]
        sizes = filtered.indptr[anchors + 1] - begins
        offsets = np.cumsum(sizes) - sizes
        group = np.repeat(np.arange(len(anchors), dtype=np.int32), sizes)
        pair = np.arange(len(group)) - offsets[group] + begins[group]
        label = lookup[owners[group], filtered.indices[pair]]
        rated = label >= 0
        chunks.append((group[rated] + ptr[0], pair[rated].astype(np.int32), label[rated]))
    return Observations(*(np.concatenate(column) for column in zip(*chunks)))


def pair_features(splits, history, filtered, base, relevance):
    counts = np.bincount(np.concatenate([s.history["item"] for s in splits.values()]),
                         minlength=history.shape[1])
    likes = np.asarray(history.sum(axis=0)).ravel()
    prior = likes.sum() / counts.sum()
    rate = (likes + 20 * prior) / (counts + 20)
    src, dst = filtered.nonzero()
    return np.column_stack([
        base, relevance, filtered.data, np.log1p(counts[dst]), rate[src], rate[dst]
    ]).astype(np.float32)


def fit_attractiveness(x, train, seed):
    model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.08, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=1, early_stopping=False, random_state=seed
    )
    model.fit(x[train.pair], train.label)
    return model, model.predict_proba(x)[:, 1]


def group_ndcg(valid, scores, k):
    order = np.lexsort((valid.pair, -scores[valid.pair], valid.group))
    group = valid.group[order]
    labels = valid.label[order]
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    sizes = np.diff(np.r_[starts, len(group)])
    ranks = np.arange(len(group)) - np.repeat(starts, sizes)
    discount = 1 / np.log2(np.arange(k) + 2)
    gains = np.r_[discount, 0][np.minimum(ranks, k)] * labels
    dcg = np.add.reduceat(gains, starts)
    positives = np.add.reduceat(labels, starts)
    ideal = np.r_[0, discount.cumsum()][np.minimum(positives, k)]
    eligible = positives > 0
    mixed = eligible & (positives < sizes)
    return dcg[eligible] / ideal[eligible], mixed[eligible]
