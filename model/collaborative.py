"""Component B - item-based collaborative filtering.

    R[u, i] = 1 if u liked i before 2020 (0 = no positive record, NOT a dislike)
    S       = cosine between item columns of R
    F(u, i) = mean of S[j, i] over the wines j that u liked

Items nobody liked have a zero column, so their similarity to everything is 0.
No training, no neighbours cut-off, no shrinkage in this first version.
"""
import hashlib
import json

import numpy as np
import scipy.sparse as sp

PARAMS = {"interaction": "binary Liked==1", "similarity": "cosine over item columns",
          "top_k": None, "shrinkage": 0, "dtype": "float64"}


def build_interactions(history, all_ids):
    """(R csr [n_users, n_items], user_ids). Every history user gets a row."""
    users = np.sort(history["UserID"].unique())
    urow = {u: i for i, u in enumerate(users)}
    icol = {w: j for j, w in enumerate(all_ids)}
    liked = history[history["Liked"] == 1]
    r = liked["UserID"].map(urow).to_numpy()
    c = liked["WineID"].map(icol).to_numpy()
    R = sp.csr_matrix((np.ones(len(liked)), (r, c)), shape=(len(users), len(all_ids)))
    R.data[:] = 1.0  # binary even if a pair were repeated
    return R, users


def item_similarity(R):
    """Dense item-item cosine matrix [n_items, n_items]."""
    R = sp.csc_matrix(R, dtype=np.float64)
    norms = np.sqrt(np.asarray(R.multiply(R).sum(axis=0)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    Rn = R @ sp.diags(inv)
    return np.asarray((Rn.T @ Rn).todense())


def cf_scores(S, hist_rows, cand_rows):
    """Mean similarity between each candidate and the user's liked wines."""
    return S[np.ix_(hist_rows, cand_rows)].mean(axis=0)


def cache_key(history_sha256, all_ids):
    blob = json.dumps({"history_sha256_lf": history_sha256, "params": PARAMS,
                       "item_index_sha256": hashlib.sha256(np.asarray(all_ids, dtype=np.int64).tobytes()).hexdigest()},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def save_similarity(path, S, all_ids, key):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, S=S, wine_ids=np.asarray(all_ids), key=np.array(key),
                        params=np.array(json.dumps(PARAMS, sort_keys=True)))


def load_similarity(path, key):
    """Return S if the cache was built from the same history + parameters, else None."""
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    return z["S"] if str(z["key"]) == key else None
