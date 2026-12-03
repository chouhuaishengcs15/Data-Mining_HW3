"""Item-item collaborative models on the binary like matrix R (history only). No knowledge features.

Every model here is an item-item weight matrix W and scores a request the same way:
    score(u, i) = sum over the wines j that u liked of W[j, i]          (= r_u W)

Formulas follow the reference implementations of the PoliMi RecSys course framework
(github.com/MaurizioFD/RecSys_Course_AT_PoliMi): Compute_Similarity_Python, RP3betaRecommender,
SLIMElasticNetRecommender.

Item-KNN (cosine with shrinkage, asymmetric cosine of Aiolli 2013)
    c[j, i] = number of users who liked both j and i,   n[i] = number of users who liked i
    W[j, i] = c[j, i] / (n[i]^a * n[j]^(1 - a) + shrink),   W[i, i] = 0
    a = 0.5 is the ordinary cosine. a -> 1 divides by the candidate's own popularity (P(j | i)),
    a -> 0 divides by the liked wine's popularity (P(i | j), which favours popular candidates).
    top-K: for each CANDIDATE i (column) only its K largest neighbours j are kept.

RP3beta (Paudel et al. 2017), a 3-step random walk user -> item -> user -> item on the
user-item graph (NOT the wine-attribute graph of KG-PPR)
    P_ui = R row-normalized (user -> item),  P_iu = R^T row-normalized (item -> user)
    W = (P_iu ^ alpha) (P_ui ^ alpha)         elementwise powers, W[j, i] = walk mass from liked wine j to i
    W[j, i] /= n[i] ^ beta                    popularity penalty on the candidate
    W[j, j] = 0; top-K per SOURCE wine j (row); rows L1-normalized

SLIM-ElasticNet (Ning & Karypis 2011)
    for each wine i:  min_w  1/(2 n_users) ||R[:, i] - R w||^2 + alpha * l1_ratio * |w|_1 + alpha (1 - l1_ratio)/2 ||w||^2
                      subject to w >= 0, w[i] = 0;      W[:, i] = w
"""
import warnings

import numpy as np
import scipy.sparse as sp

KNN_TOPK = [20, 50, 100, 200, None]            # None = keep all neighbours
KNN_SHRINK = [0, 10, 50, 100]
KNN_ASYM = [0.3, 0.4, 0.5, 0.6, 0.7]
RP3_ALPHA = [0.5, 0.75, 1.0]
RP3_BETA = [0.0, 0.2, 0.4, 0.6]
RP3_TOPK = [100, None]
SLIM_ALPHA = [0.001, 0.003, 0.01]
SLIM_L1 = [0.1, 0.5]


def co_counts(R):
    """(C dense [n_items, n_items] co-like counts, n = likes per item)."""
    R = sp.csr_matrix(R, dtype=np.float64)
    C = np.asarray((R.T @ R).todense())
    return C, np.diag(C).copy()


def keep_topk(W, k, axis):
    """Keep the k largest entries along `axis` (0: per column, 1: per row); ties -> lower index. Zeros stay zero."""
    if k is None or k >= W.shape[axis]:
        return W
    M = W if axis == 1 else W.T
    idx = np.argsort(-M, axis=1, kind="stable")[:, :k]
    out = np.zeros_like(M)
    rows = np.arange(M.shape[0])[:, None]
    out[rows, idx] = M[rows, idx]
    return out if axis == 1 else out.T


def knn(C, n, asym=0.5, shrink=0.0, topk=None):
    """Item-KNN weight matrix. asym = 0.5 is the cosine."""
    if not 0 <= asym <= 1 or shrink < 0:
        raise ValueError("asym must be in [0, 1] and shrink >= 0")
    den = np.power(n, 1.0 - asym)[:, None] * np.power(n, asym)[None, :] + shrink      # [j, i]
    W = np.divide(C, den, out=np.zeros_like(C, dtype=np.float64), where=den > 0)
    np.fill_diagonal(W, 0.0)
    return keep_topk(W, topk, axis=0)


def rp3beta(R, alpha=1.0, beta=0.0, topk=None, normalize=True):
    """RP3beta weight matrix [source wine j, candidate i]."""
    if alpha <= 0 or beta < 0:
        raise ValueError("alpha must be > 0 and beta >= 0")
    R = sp.csr_matrix(R, dtype=np.float64)
    du = np.asarray(R.sum(axis=1)).ravel()
    di = np.asarray(R.sum(axis=0)).ravel()
    inv = lambda d: np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)  # noqa: E731
    Pui = (sp.diags(inv(du)) @ R).tocsr()
    Piu = (sp.diags(inv(di)) @ R.T).tocsr()
    if alpha != 1.0:
        Pui, Piu = Pui.power(alpha), Piu.power(alpha)
    W = np.asarray((Piu @ Pui).todense())
    W = W * np.where(di > 0, np.power(np.maximum(di, 1.0), -beta), 0.0)[None, :]
    np.fill_diagonal(W, 0.0)
    W = keep_topk(W, topk, axis=1)
    if normalize:
        s = W.sum(axis=1, keepdims=True)
        W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
    return W


def slim_elasticnet(R, alpha, l1_ratio, max_iter=200, tol=1e-4):
    """SLIM weight matrix; one positive elastic-net regression per wine (deterministic cyclic updates)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNet
    X = sp.csc_matrix(R, dtype=np.float64)
    n_items = X.shape[1]
    W = np.zeros((n_items, n_items))
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, positive=True, fit_intercept=False, copy_X=False,
                       selection="cyclic", max_iter=max_iter, tol=tol)
    not_converged = 0
    for i in range(n_items):
        lo, hi = X.indptr[i], X.indptr[i + 1]
        if hi == lo:
            continue                                   # nobody liked wine i: nothing to predict
        y = np.asarray(X[:, i].todense()).ravel()
        saved = X.data[lo:hi].copy()
        X.data[lo:hi] = 0.0                            # w[i] = 0: the wine must not explain itself
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y)
            not_converged += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        X.data[lo:hi] = saved
        W[:, i] = model.coef_
        W[i, i] = 0.0
    return W, {"columns_not_converged": int(not_converged), "nonzero_weights": int((W != 0).sum()),
               "density": float((W != 0).mean())}


def sum_scores(W, hist_rows, cand_rows):
    """r_u W restricted to the candidates."""
    return W[np.ix_(hist_rows, cand_rows)].sum(axis=0)
