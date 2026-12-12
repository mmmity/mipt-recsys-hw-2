import numpy as np
from scipy.sparse import csr_matrix


def known_items(split):
    return np.concatenate([part["item"] for part in split])


def positive_history(splits, n_items):
    rows = []
    for split in splits.values():
        ratings = np.concatenate(split)
        rows.append(ratings["item"][ratings["rating"] == 1])
    indices = np.concatenate(rows)
    indptr = np.cumsum([0] + [len(row) for row in rows])
    return csr_matrix((np.ones(len(indices)), indices, indptr),
                      shape=(len(rows), n_items))


def top_k(ids, scores, popular, k):
    if len(ids) > k:
        cutoff = np.partition(scores, -k)[-k]
        chosen = np.flatnonzero(scores > cutoff)
        tied = np.flatnonzero(scores == cutoff)
        take = np.r_[chosen, tied[:k - len(chosen)]]
        ids, scores = ids[take], scores[take]
    ranked = ids[np.lexsort((ids, -scores))]
    if len(ranked) < k:
        extra = popular[~np.isin(popular, ranked)]
        ranked = np.r_[ranked, extra[:k - len(ranked)]]
    return ranked


def recommend(splits, filtered, relevance, attractiveness, k, batch=256, *, history=None):
    positives = positive_history(splits, filtered.shape[0]) if history is None else history
    popularity = np.argsort(-np.asarray(positives.sum(axis=0)).ravel(), kind="stable")
    matrices = [csr_matrix((score, filtered.indices, filtered.indptr), shape=filtered.shape)
                for score in (relevance, attractiveness)]
    recommendations = np.empty((len(splits), 3, k), dtype=np.int32)
    seen = np.zeros(filtered.shape[0], dtype=bool)
    users = list(splits.values())
    short = 0
    for start in range(0, len(users), batch):
        block = positives[start:start + batch]
        rel, attr = [block @ matrix for matrix in matrices]
        rel.sort_indices()
        attr.sort_indices()
        assert np.array_equal(rel.indptr, attr.indptr) and np.array_equal(rel.indices, attr.indices)
        for u in range(block.shape[0]):
            known = known_items(users[start + u])
            seen[known] = True
            pool = popularity[:len(known) + k]
            popular = pool[~seen[pool]][:k]
            a, b = rel.indptr[u:u + 2]
            ids = rel.indices[a:b]
            mask = ~seen[ids]
            ids = ids[mask]
            short += len(ids) < k
            result = recommendations[start + u]
            result[0] = popular
            result[1] = top_k(ids, rel.data[a:b][mask], popular, k)
            result[2] = top_k(ids, attr.data[a:b][mask], popular, k)
            assert not seen[result].any()
            seen[known] = False
    assert (np.diff(np.sort(recommendations, axis=2), axis=2) > 0).all()
    return recommendations, short


def user_metrics(ranked, targets):
    k = ranked.shape[1]
    discount = 1 / np.log2(np.arange(k) + 2)
    hits = np.isin(ranked, list(targets))
    ndcg = hits @ discount / discount[:min(k, len(targets))].sum()
    recall = hits.sum(axis=1) / len(targets)
    return np.column_stack((ndcg, recall))
