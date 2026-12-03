"""L2-D: feature-enhanced EASE (math, scale rule, frozen config)."""
import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import collaborative
import ease
import fease
import p3data

L2D = p3data.ROOT / "results" / "P3_L2D"
R_TOY = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 1]], float)
X_TOY = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]], float)
X_TOY /= np.linalg.norm(X_TOY, axis=1, keepdims=True)


def test_rho_zero_is_exactly_plain_ease():
    G, K = ease.gram(sp.csr_matrix(R_TOY)), fease.feature_gram(X_TOY)
    assert np.array_equal(fease.fit(G, K, 0.0, 2.0), ease.fit(G, 2.0))
    assert not np.allclose(fease.fit(G, K, 1.0, 2.0), ease.fit(G, 2.0))


def test_equals_ease_on_the_stacked_matrix_of_users_and_feature_pseudo_users():
    G, K = ease.gram(sp.csr_matrix(R_TOY)), fease.feature_gram(X_TOY)
    rho, lam = 0.7, 1.5
    eta = fease.eta_from_rho(G, K, rho)
    Z = np.vstack([R_TOY, np.sqrt(eta) * X_TOY.T])           # each feature is a weighted pseudo-user
    assert np.allclose(Z.T @ Z, G + eta * K)
    B = fease.fit(G, K, rho, lam)
    assert np.allclose(B, ease.fit(Z.T @ Z, lam), atol=1e-12) and np.all(np.diag(B) == 0)
    # stationarity of ||R - RB||^2 + eta ||X^T - X^T B||^2 + lam ||B||^2 under diag(B) = 0:
    # (G + eta K + lam I) B - (G + eta K) is non-zero only on the diagonal
    resid = (G + eta * K + lam * np.eye(5)) @ B - (G + eta * K)
    assert np.allclose(resid - np.diag(np.diag(resid)), 0, atol=1e-10)
    # and it really is a minimum: random feasible perturbations do not lower the objective
    obj = lambda M: ((R_TOY - R_TOY @ M) ** 2).sum() + eta * ((X_TOY.T - X_TOY.T @ M) ** 2).sum() + lam * (M ** 2).sum()  # noqa: E731
    rng = np.random.default_rng(0)
    for _ in range(20):
        D = rng.normal(scale=1e-3, size=B.shape)
        np.fill_diagonal(D, 0)
        assert obj(B + D) >= obj(B) - 1e-12


def test_scale_rule():
    G, K = ease.gram(sp.csr_matrix(R_TOY)), fease.feature_gram(X_TOY)
    assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T)
    assert fease.eta_from_rho(G, K, 2.0) == pytest.approx(2.0 * np.mean(np.diag(G)) / 1.0)
    assert fease.eta_from_rho(G, 5 * K, 2.0) == pytest.approx(fease.eta_from_rho(G, K, 2.0) / 5)   # invariant to rescaling X
    assert np.allclose(fease.fit(G, 5 * K, 2.0, 1.0), fease.fit(G, K, 2.0, 1.0))
    with pytest.raises(ValueError):
        fease.eta_from_rho(G, K, -0.1)


def test_real_matrices_same_eta_for_raw_and_processed(bundle):
    import content
    R, _ = collaborative.build_interactions(p3data.load_history(), bundle.all_ids)
    G = ease.gram(R)
    etas = {}
    for v in ("raw", "processed"):
        X, _ = content.load_features(v, bundle.all_ids)
        K = fease.feature_gram(X)
        assert K.shape == (1007, 1007) and np.allclose(np.diag(K), 1, atol=1e-5)
        etas[v] = fease.eta_from_rho(G, K, 1.0)
        B = fease.fit(G, K, 0.3)
        assert np.isfinite(B).all() and np.all(np.diag(B) == 0)
    assert etas["raw"] == pytest.approx(etas["processed"], rel=1e-6) == pytest.approx(57696 / 1007, rel=1e-6)


def test_config_frozen_rules_and_strict_pairs():
    import run_l2b
    import run_l2d
    cfg, digest = run_l2d.load_frozen_config()
    assert len(digest) == 64 and cfg["inputs"] == run_l2d.l2c.input_hashes()
    assert cfg["criteria"] == run_l2b.CRITERIA and cfg["lambda"] == 300 and cfg["rho_grid_planned"] == fease.RHOS
    assert cfg["scale_correction"]["applied"] == (cfg["rho_grid_used"] != cfg["rho_grid_planned"])
    tun = pd.read_csv(L2D / "tuning_validation_A.csv")
    assert set(tun["split"]) == {"A"} and set(tun["rho"]) == set(cfg["rho_grid_used"])
    raw = tun[tun.variant == "raw"].drop(columns=["feasible", "overall_diff_vs_itemcf", "tail_gain_vs_itemcf", "meets_tail_target"])
    p, _ = run_l2d.select_primary(raw, cfg["reference_on_A"]["item_cf"])
    assert (p is not None and float(p["rho"])) == (cfg["primary_common"] and cfg["primary_common"]["rho"])
    assert float(run_l2d.select_secondary(raw)["rho"]) == cfg["secondary_common"]["rho"]
    # rho = 0 rows are plain EASE and identical for both variants
    z = tun[tun.rho == 0]
    assert z["NDCG@10"].nunique() == 1 and not z["feasible"].any()
    man = json.loads((L2D / "experiment_manifest.json").read_text(encoding="utf-8"))["models"]
    for a, b in (("FE_EASE_Raw", "FE_EASE_Processed"), ("FE_EASEmax_Raw", "FE_EASEmax_Processed")):
        if a in man:
            assert man[a]["rho"] == man[b]["rho"] and man[a]["setting"] == man[b]["setting"]
    assert man["EASE"]["rho"] == 0.0


def test_outputs_match_manifest_and_earlier_gates_untouched():
    man = json.loads((L2D / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert man["answers_of_test_split_read"] is False and man["test_evaluation_run"] is False
    assert man["reference_regression_max_abs_diff_vs_gate4"] < 1e-6
    for name, digest in man["deterministic_outputs_sha256"].items():
        assert p3data.sha256_bytes(L2D / name) == digest, name
    for folder in ("P3", "P3_L2", "P3_L2B", "P3_L2C"):
        prev = json.loads((p3data.ROOT / "results" / folder / "experiment_manifest.json").read_text(encoding="utf-8"))
        for name, digest in prev["deterministic_outputs_sha256"].items():
            assert p3data.sha256_bytes(p3data.ROOT / "results" / folder / name) == digest, f"{folder}/{name}"
