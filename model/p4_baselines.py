"""P4 Baselines: classic RecSys methods taught in DM115-1-08 & HW3.pptx that P3 did not implement.

All models use ONLY P1 history.csv (2012-2019, Liked==1) and catalog/wines metadata.
Test answers and data/source/ are blocked at runtime via p3data -> guard.install().

Implemented baselines:
1. Random   : Uniform random ranking over candidates (lower bound; multi-seed).
2. UserCF   : User-based Collaborative Filtering (cosine over binary liked vectors,
              top-K neighbors, self-excluded).
3. PureSVD  : Spectral Matrix Factorization via TruncatedSVD on binary R
              (Cremonesi et al., RecSys 2010), fold-in scoring h @ V @ V.T.
4. BPR_MF   : Bayesian Personalized Ranking Matrix Factorization (Rendle et al.,
              UAI 2009; explicitly listed in HW3.pptx Slide 13), mini-batch SGD
              with L2 regularization (multi-seed).
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

import collaborative


def score_random(bundle, seed=0):
    """Uniform random scores in [0, 1) for every (question, catalog item)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    S = rng.random((bundle.n, len(bundle.items)))
    elapsed = time.perf_counter() - t0
    return S, {"build_sec": 0.0, "infer_sec": elapsed, "infer_ms_per_q": elapsed * 1000.0 / bundle.n}


def fit_score_usercf(history, bundle, top_k=100, shrink=0.0):
    """User-based CF: cosine similarity between each question's history vector and training users.

    Self-similarity (same UserID in training matrix R) is masked out so a user's own
    training row never inflates their neighbor weights.
    """
    t0 = time.perf_counter()
    R, train_users = collaborative.build_interactions(history, bundle.all_ids)
    R = sp.csr_matrix(R, dtype=np.float64)
    u_norms = np.sqrt(np.asarray(R.multiply(R).sum(axis=1)).ravel())
    u_inv = np.divide(1.0, u_norms, out=np.zeros_like(u_norms), where=u_norms > 0)
    R_norm = sp.diags(u_inv) @ R  # [n_train_users, n_all_items]
    R_cat = R[:, bundle.item_rows].tocsr()  # [n_train_users, n_catalog]
    uid_to_row = {int(u): idx for idx, u in enumerate(train_users)}
    build_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    # Build query matrix Q [n_questions, n_all_items] from bundle.hist_rows
    q_rows, q_cols = [], []
    for i, hr in enumerate(bundle.hist_rows):
        q_rows.extend([i] * len(hr))
        q_cols.extend(hr.tolist())
    Q = sp.csr_matrix(
        (np.ones(len(q_rows), dtype=np.float64), (q_rows, q_cols)),
        shape=(bundle.n, len(bundle.all_ids)),
    )
    q_norms = np.sqrt(np.asarray(Q.multiply(Q).sum(axis=1)).ravel())
    q_inv = np.divide(1.0, q_norms, out=np.zeros_like(q_norms), where=q_norms > 0)
    Q_norm = sp.diags(q_inv) @ Q

    # Process in chunks to keep memory small
    S = np.zeros((bundle.n, len(bundle.items)), dtype=np.float64)
    chunk = 512
    for start in range(0, bundle.n, chunk):
        end = min(start + chunk, bundle.n)
        sim = (Q_norm[start:end] @ R_norm.T).toarray()  # [chunk, n_train_users]
        if shrink > 0.0:
            # Overlap count = Q @ R.T
            ov = (Q[start:end] @ R.T).toarray()
            sim = sim * (ov / (ov + shrink))
        # Mask self-similarity
        for local_i, global_i in enumerate(range(start, end)):
            u_row = uid_to_row.get(int(bundle.user_ids[global_i]))
            if u_row is not None:
                sim[local_i, u_row] = 0.0
        if top_k is not None and top_k < sim.shape[1]:
            # Keep only top_k positive similarities per question
            idx = np.argpartition(sim, -top_k, axis=1)[:, -top_k:]
            masked = np.zeros_like(sim)
            rows = np.arange(end - start)[:, None]
            masked[rows, idx] = np.maximum(sim[rows, idx], 0.0)
            sim = masked
        else:
            sim = np.maximum(sim, 0.0)
        denom = sim.sum(axis=1, keepdims=True)
        scores = sim @ R_cat
        S[start:end] = np.divide(scores, denom, out=np.zeros_like(scores), where=denom > 0)

    infer_sec = time.perf_counter() - t1
    return S, {
        "build_sec": build_sec,
        "infer_sec": infer_sec,
        "infer_ms_per_q": infer_sec * 1000.0 / bundle.n,
    }


def fit_score_puresvd(history, bundle, n_factors=32, seed=0):
    """PureSVD Matrix Factorization (Cremonesi et al., RecSys 2010).

    Computes top-d right singular vectors V_d of binary R [n_users, n_all_items].
    Fold-in score for user with liked history h is (h @ V_d) @ V_d[catalog].T.
    """
    t0 = time.perf_counter()
    R, _ = collaborative.build_interactions(history, bundle.all_ids)
    R = sp.csr_matrix(R, dtype=np.float64)
    # Deterministic initialization via rng
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(R.shape))
    _, _, vt = svds(R, k=n_factors, v0=v0)
    V = vt.T  # [n_all_items, n_factors]
    V_cat = V[bundle.item_rows]  # [n_catalog, n_factors]
    build_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    U_q = np.zeros((bundle.n, n_factors), dtype=np.float64)
    for i, hr in enumerate(bundle.hist_rows):
        U_q[i] = V[hr].sum(axis=0)
    S = U_q @ V_cat.T
    infer_sec = time.perf_counter() - t1
    return S, {
        "build_sec": build_sec,
        "infer_sec": infer_sec,
        "infer_ms_per_q": infer_sec * 1000.0 / bundle.n,
    }


def fit_score_bpr_mf(
    history,
    bundle,
    n_factors=64,
    lr=0.05,
    reg=0.01,
    n_epochs=30,
    batch_size=1024,
    seed=0,
):
    """BPR-MF (Rendle et al., UAI 2009) trained with mini-batch SGD on binary Liked==1.

    Samples (u, i+, i-) where (u, i+) is a positive training interaction and i- is
    uniformly sampled from items not liked by u in history.
    """
    t0 = time.perf_counter()
    R, train_users = collaborative.build_interactions(history, bundle.all_ids)
    R = sp.csr_matrix(R, dtype=np.float64)
    n_users, n_items = R.shape
    uid_to_row = {int(u): idx for idx, u in enumerate(train_users)}

    # Precompute positive pairs and per-user liked sets for fast negative sampling
    coo = R.tocoo()
    pos_u = coo.row.astype(np.int32)
    pos_i = coo.col.astype(np.int32)
    n_pos = len(pos_u)
    user_pos_sets = [set(R.indices[R.indptr[u]:R.indptr[u + 1]].tolist()) for u in range(n_users)]

    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(n_factors)
    P = rng.normal(0.0, scale, size=(n_users, n_factors))
    Q = rng.normal(0.0, scale, size=(n_items, n_factors))
    b = np.zeros(n_items, dtype=np.float64)

    for _ in range(n_epochs):
        perm = rng.permutation(n_pos)
        u_shuf = pos_u[perm]
        i_shuf = pos_i[perm]
        # Sample negative items uniformly, re-sampling collisions
        j_shuf = rng.integers(0, n_items, size=n_pos, dtype=np.int32)
        for idx in range(n_pos):
            u_set = user_pos_sets[u_shuf[idx]]
            while j_shuf[idx] in u_set:
                j_shuf[idx] = int(rng.integers(0, n_items))

        for start in range(0, n_pos, batch_size):
            end = min(start + batch_size, n_pos)
            u = u_shuf[start:end]
            i = i_shuf[start:end]
            j = j_shuf[start:end]

            pu = P[u]
            qi = Q[i]
            qj = Q[j]
            x_uij = np.sum(pu * (qi - qj), axis=1) + b[i] - b[j]
            # sigmoid(-x_uij)
            sig = 1.0 / (1.0 + np.exp(np.clip(x_uij, -30.0, 30.0)))
            sig_col = sig[:, None]

            grad_u = sig_col * (qi - qj) - reg * pu
            grad_i = sig_col * pu - reg * qi
            grad_j = -sig_col * pu - reg * qj
            grad_bi = sig - reg * b[i]
            grad_bj = -sig - reg * b[j]

            np.add.at(P, u, lr * grad_u)
            np.add.at(Q, i, lr * grad_i)
            np.add.at(Q, j, lr * grad_j)
            np.add.at(b, i, lr * grad_bi)
            np.add.at(b, j, lr * grad_bj)

    build_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    Q_cat = Q[bundle.item_rows]
    b_cat = b[bundle.item_rows]
    q_urows = np.array([uid_to_row[int(u)] for u in bundle.user_ids], dtype=np.int32)
    S = P[q_urows] @ Q_cat.T + b_cat[None, :]
    infer_sec = time.perf_counter() - t1

    return S, {
        "build_sec": build_sec,
        "infer_sec": infer_sec,
        "infer_ms_per_q": infer_sec * 1000.0 / bundle.n,
    }
