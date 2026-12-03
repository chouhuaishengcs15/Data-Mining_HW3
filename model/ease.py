"""EASE (Steck, WWW 2019, arXiv:1905.03375) on the same binary matrix R as item-CF.

    G = R^T R + lambda * I              (float64, symmetric positive definite for lambda > 0)
    P = G^-1                            (Cholesky solve, not a generic inverse)
    B[i, j] = -P[i, j] / P[j, j],  B[j, j] = 0
    score(u, j) = sum over the wines i that u liked of B[i, j]        (= r_u B)

Closed form, no iterations, no randomness. lambda is the only hyperparameter.
"""
import numpy as np
import scipy.linalg
import scipy.sparse as sp

LAMBDAS = [1, 10, 30, 100, 300, 1000]
PARAMS = {"interaction": "binary Liked==1 (same R as item-CF)", "solver": "Cholesky (scipy.linalg.cho_solve)",
          "dtype": "float64", "diagonal": "0"}


def gram(R):
    """Dense item-item co-like counts R^T R."""
    R = sp.csr_matrix(R, dtype=np.float64)
    return np.asarray((R.T @ R).todense())


def fit(G, lam):
    """Item-item weight matrix B for one lambda. G is R^T R (not modified)."""
    if lam <= 0:
        raise ValueError("lambda must be positive")
    A = G + lam * np.eye(G.shape[0])
    P = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A, lower=True), np.eye(G.shape[0]))
    P = (P + P.T) / 2.0                      # remove the rounding asymmetry of the solve
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def ease_scores(B, hist_rows, cand_rows):
    """r_u B restricted to the candidates (r_u is 1 on the liked wines)."""
    return B[np.ix_(hist_rows, cand_rows)].sum(axis=0)
