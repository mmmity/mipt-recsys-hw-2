import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sparse_dot_topn import sp_matmul_topn


def history_matrix(splits, n_items):
    rows = [s.history["item"][s.history["rating"] == 1] for s in splits.values()]
    indptr = np.cumsum([0] + [len(row) for row in rows])
    indices = np.concatenate(rows)
    return csr_matrix((np.ones(indices.size, dtype=np.float32), indices, indptr),
                      shape=(len(rows), n_items))


def neighbors(left, right, limit):
    result = sp_matmul_topn(left.tocsr(), right.tocsr(), top_n=limit + 1, sort=True)
    result.setdiag(0)
    result.eliminate_zeros()
    for start, end in zip(result.indptr[:-1], result.indptr[1:]):
        if end - start > limit:
            scores = result.data[start:end]
            scores[scores.argmin()] = 0
    result.eliminate_zeros()
    result.sort_indices()
    return result


def build_pairs(history, texts, graph_k=60, text_k=20, beta=0.5):
    degree = np.asarray(history.sum(axis=0)).ravel()
    users = np.asarray(history.sum(axis=1)).ravel()
    safe = np.maximum(degree, 1)
    left = history.T.multiply((1 / safe)[:, None])
    right = history.multiply((1 / np.maximum(users, 1))[:, None])
    graph = neighbors(left, right.multiply(safe ** (-beta)), graph_k)

    tfidf = TfidfVectorizer(min_df=3, max_df=0.01, dtype=np.float32).fit_transform(texts)
    content = neighbors(tfidf, tfidf.T, text_k)
    pairs = (graph + content).tocsr()
    pairs.sort_indices()
    src, dst = pairs.nonzero()
    graph_score = np.asarray(graph[src, dst]).ravel()
    text_score = np.asarray(content[src, dst]).ravel()
    missing = np.flatnonzero(text_score == 0)
    for start in range(0, len(missing), 20000):
        ix = missing[start:start + 20000]
        product = tfidf[src[ix]].multiply(tfidf[dst[ix]])
        text_score[ix] = np.asarray(product.sum(axis=1)).ravel()

    features = np.column_stack([
        text_score, np.log1p(graph_score * 1e5),
        np.log1p(degree[src]), np.log1p(degree[dst]),
    ])
    for matrix in (graph, content):
        sums = np.asarray(matrix.sum(axis=1)).ravel()
        matrix.data /= np.repeat(np.maximum(sums, 1e-12), np.diff(matrix.indptr))
    weights = (graph + content).tocsr()
    weights.sort_indices()
    assert np.array_equal(weights.indices, dst)
    return weights, src, dst, features


def fit_filter(features, train_idx, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    model.fit(features[train_idx], labels)
    scores = model.predict_proba(features)[:, 1]
    return model, scores


def candidate_recall(history, weights, splits, targets, limit, batch=256):
    popularity = np.argsort(-np.asarray(history.sum(axis=0)).ravel(), kind="stable")
    uids = list(splits)
    recalls = []
    seen = np.zeros(history.shape[1], dtype=bool)
    for start in range(0, len(uids), batch):
        scores = history[start:start + batch] @ weights
        scores.sort_indices()
        for row, uid in enumerate(uids[start:start + batch]):
            if uid not in targets:
                continue
            h, train, _ = splits[uid]
            seen[h["item"]] = True
            seen[train["item"]] = True
            lo, hi = scores.indptr[row:row + 2]
            ids = scores.indices[lo:hi]
            if not history.indptr[start + row + 1] - history.indptr[start + row]:
                ids = popularity[~seen[popularity]][:limit]
            else:
                mask = ~seen[ids]
                ids = ids[mask]
                values = scores.data[lo:hi][mask]
                if ids.size > limit:
                    cutoff = np.partition(values, -limit)[-limit]
                    above = ids[values > cutoff]
                    ids = np.r_[above, ids[values == cutoff][:limit - len(above)]]
            seen[h["item"]] = False
            seen[train["item"]] = False
            recalls.append(len(targets[uid].intersection(ids)) / len(targets[uid]))
    assert len(recalls) == len(targets)
    return np.mean(recalls)
