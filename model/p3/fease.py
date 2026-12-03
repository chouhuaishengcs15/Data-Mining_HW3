"""Feature-enhanced EASE: wine metadata enters the item-item learning problem itself.

    minimize over B   ||R - R B||_F^2  +  eta * ||T - T B||_F^2  +  lambda * ||B||_F^2     subject to diag(B) = 0
        R  binary like matrix [users, wines] (history only)
        T  = X^T, the feature-by-wine matrix; X is P2's item feature matrix [wines, features]

Each metadata feature acts as a weighted pseudo-user that "likes" the wines carrying it. Stacking
Z = [R ; sqrt(eta) X^T] turns the objective into plain EASE on Z, so the closed form is unchanged:

    G = Z^T Z + lambda I = R^T R + eta * X X^T + lambda I
    P = G^-1,   B[i, j] = -P[i, j] / P[j, j]  (i != j),   B[j, j] = 0,   score(u) = r_u B

This is the collective EASE of Jeunen et al. (2020) restricted to item side information, as quoted in
Eq. 6 of the FEASE paper (arXiv:2504.02288). It is NOT a reproduction of FEASE: FEASE also stacks user
attributes and adds a prior ||B - S_content||^2 for cold items; neither is used here.

Scale. diag(R^T R) is the like count of a wine (mean about 57), diag(X X^T) is 1 because P2
L2-normalizes every row. eta is therefore set through a dimensionless strength rho:

    eta = rho * mean(diag(R^T R)) / mean(diag(X X^T))

so rho = 1 gives the metadata block the same average diagonal mass as the interactions. The same
rule and the same rho are used for the raw and the processed feature matrix. rho = 0 is plain EASE.
"""
import numpy as np

import ease

RHOS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
RHO_EXTENSION = [30.0, 100.0]          # used once, only if the selected rho is the largest of RHOS
LAMBDA = 300                           # from Gate 2 (EASE), not re-tuned


def feature_gram(X):
    """K = X X^T [wines, wines] for an item feature matrix X [wines, features]."""
    X = np.asarray(X, dtype=np.float64)
    return X @ X.T


def eta_from_rho(G, K, rho):
    """Metadata weight that gives the feature block `rho` times the mean diagonal mass of R^T R."""
    if rho < 0:
        raise ValueError("rho must be non-negative")
    return float(rho) * float(np.mean(np.diag(G))) / float(np.mean(np.diag(K)))


def fit(G, K, rho, lam=LAMBDA):
    """Item-item weight matrix of the feature-enhanced EASE. rho = 0 returns exactly ease.fit(G, lam)."""
    if rho == 0:
        return ease.fit(G, lam)
    return ease.fit(G + eta_from_rho(G, K, rho) * K, lam)
