"""Component A - content-based score.

    profile_u = L2( mean of x_j over the wines u liked before 2020 )   (uniform pooling)
    C(u, i)   = profile_u . x_i        (rows of X are already L2-normalized by P2)

The feature matrices are P2's; this module only reads them.
"""
import json

import numpy as np

from p3data import ROOT  # also sets sys.path for the P2 module

from wine_kg import item_features, load_item_features  # noqa: E402

VARIANTS = ("raw", "processed", "processed_tuned")
P2_SUMMARY = ROOT / "results" / "EDA" / "feature_check_val.json"


def p2_tuned_weights():
    """Field weights P2 tuned on Validation A (read from P2's own result file)."""
    return json.loads(P2_SUMMARY.read_text(encoding="utf-8"))["tuned_field_weights"]


def load_features(variant, all_ids=None):
    """(X float64 [1007, d], wine_ids). `processed` uses P2's DEFAULT_WEIGHTS."""
    if variant in ("raw", "processed"):
        X, ids, _ = load_item_features(variant)
    elif variant == "processed_tuned":
        X, ids, _ = item_features("processed", weights=p2_tuned_weights())
    else:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if all_ids is not None and not np.array_equal(ids, all_ids):
        raise ValueError("feature rows are not aligned with the sorted WineID index")
    return X.astype(np.float64), ids


def user_profile(X, hist_rows):
    p = X[hist_rows].mean(axis=0)
    return p / max(np.linalg.norm(p), 1e-12)


def content_scores(X, hist_rows, cand_rows):
    """Cosine between the user profile and each candidate wine."""
    return X[cand_rows] @ user_profile(X, hist_rows)
