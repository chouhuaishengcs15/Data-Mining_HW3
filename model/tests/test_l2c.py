"""L2-C: item-KNN, RP3beta, SLIM-ElasticNet, LightFM inputs / outputs, Holm, frozen config."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import collaborative
import neighbors
import p3data

P3 = Path(__file__).resolve().parents[1]
L2C = p3data.ROOT / "results" / "P3_L2C"
TOY = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 1]], float)


def test_knn_plain_cosine_equals_the_gate1_item_cf_matrix(bundle):
    R, _ = collaborative.build_interactions(p3data.load_history(), bundle.all_ids)
    C, n = neighbors.co_counts(R)
    assert C.shape == (1007, 1007) and n.sum() == 57696 and np.allclose(C, C.T)
    S = collaborative.item_similarity(R)
    np.fill_diagonal(S, 0.0)
    assert np.allclose(neighbors.knn(C, n, 0.5, 0.0, None), S, atol=1e-12)


def test_knn_formula_shrinkage_asymmetry_and_topk():
    C, n = neighbors.co_counts(sp.csr_matrix(TOY))
    assert n.tolist() == [3, 3, 3, 2, 2] and C[0, 3] == 2
    W = neighbors.knn(C, n, 0.5, 0.0)
    assert W[0, 3] == pytest.approx(2 / np.sqrt(3 * 2)) and np.all(np.diag(W) == 0)
    assert neighbors.knn(C, n, 0.5, 10.0)[0, 3] == pytest.approx(2 / (np.sqrt(6) + 10))
    # W[j, i] = c / (n_i^a * n_j^(1-a)): a = 1 divides by the candidate's count, a = 0 by the liked wine's count
    assert neighbors.knn(C, n, 1.0, 0.0)[0, 3] == pytest.approx(2 / 2) and neighbors.knn(C, n, 0.0, 0.0)[0, 3] == pytest.approx(2 / 3)
    K = neighbors.knn(C, n, 0.5, 0.0, topk=2)
    assert ((K != 0).sum(axis=0) <= 2).all()                              # at most 2 neighbours per candidate (column)
    for i in range(5):                                                    # the kept ones are the largest of that column
        assert np.sort(K[:, i])[::-1][:2].tolist() == np.sort(W[:, i])[::-1][:2].tolist()
    with pytest.raises(ValueError):
        neighbors.knn(C, n, 1.5, 0.0)


def test_rp3beta_hand_computed_and_properties():
    R = sp.csr_matrix(TOY)
    W = neighbors.rp3beta(R, alpha=1.0, beta=0.0, topk=None, normalize=False)
    Pui = TOY / TOY.sum(axis=1, keepdims=True)
    Piu = TOY.T / TOY.T.sum(axis=1, keepdims=True)
    ref = Piu @ Pui
    np.fill_diagonal(ref, 0.0)
    assert np.allclose(W, ref)
    # item 3 -> users 1, 2 (1/2 each) -> item 0 with probability 1/3 from each user
    assert W[3, 0] == pytest.approx(0.5 * (1 / 3) + 0.5 * (1 / 3))
    Wb = neighbors.rp3beta(R, 1.0, 0.5, None, normalize=False)
    assert np.allclose(Wb, ref / np.sqrt(TOY.sum(axis=0))[None, :])        # popularity penalty on the candidate (column)
    Wn = neighbors.rp3beta(R, 0.75, 0.4, topk=2)
    assert np.allclose(Wn.sum(axis=1), 1) and ((Wn != 0).sum(axis=1) <= 2).all() and (Wn >= 0).all() and np.all(np.diag(Wn) == 0)
    with pytest.raises(ValueError):
        neighbors.rp3beta(R, 0.0, 0.1)


def test_slim_is_non_negative_zero_diagonal_and_repeatable():
    R = sp.csr_matrix(np.vstack([TOY] * 6))
    W, info = neighbors.slim_elasticnet(R, 0.001, 0.1)
    W2, _ = neighbors.slim_elasticnet(R, 0.001, 0.1)
    assert (W >= 0).all() and np.all(np.diag(W) == 0) and np.array_equal(W, W2) and info["nonzero_weights"] > 0
    assert np.array_equal(R.toarray(), np.vstack([TOY] * 6))               # the input matrix is restored
    strong, _ = neighbors.slim_elasticnet(R, 10.0, 0.5)
    assert (strong == 0).all()                                             # heavy regularization -> empty model


def test_sum_scores_and_complete_rankings_on_real_data(bundle):
    import hybrid
    R, _ = collaborative.build_interactions(p3data.load_history(), bundle.all_ids)
    W = neighbors.rp3beta(R, 0.75, 0.4, 100)
    assert np.isfinite(W).all()
    for i in (0, 77, 4000):
        v = bundle.valid[i]
        s = neighbors.sum_scores(W, bundle.hist_rows[i], bundle.item_rows[v])
        assert np.allclose(s, W[bundle.hist_rows[i]].sum(axis=0)[bundle.item_rows[v]]) and np.isfinite(s).all()
        ranked = bundle.items[v][hybrid.rank_order(s, bundle.items[v])]
        assert np.array_equal(np.sort(ranked), bundle.candidates(i)) and len(set(ranked.tolist())) == len(ranked)


def test_holm_correction():
    import run_l2c
    assert np.allclose(run_l2c.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(run_l2c.holm([0.5, 0.5]), [1.0, 1.0]) and run_l2c.holm([0.02])[0] == 0.02
    assert run_l2c.boot_p({"share_boot_above_0": 0.0, "n_boot": 2000}) == 1 / 2000


def test_lightfm_training_script_sees_only_history_and_features():
    tree = ast.parse((P3 / "lightfm_train.py").read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
            {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not {"load_answers", "load_questions", "evaluate", "p3data"} & names
    doc = ast.get_docstring(tree)
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc]
    files = [s for s in strings if s.endswith((".csv", ".jsonl"))]
    assert files and set(files) == {"history.csv"}


def test_lightfm_inputs_are_recorded_and_not_renormalized():
    cfg = json.loads((L2C / "candidate_config.json").read_text(encoding="utf-8"))["lightfm"]
    m = cfg["item_feature_matrices"]
    assert m["LF0"]["shape"] == [1007, 1007] and m["LF1"]["shape"] == [1007, 1007 + 1476] and m["LF2"]["shape"] == [1007, 1007 + 1403]
    for v in ("LF1", "LF2"):                 # P2's matrix reaches the model with unit row norm, i.e. unchanged
        assert abs(m[v]["metadata_row_l2_norm_min"] - 1) < 1e-5 and abs(m[v]["metadata_row_l2_norm_max"] - 1) < 1e-5
        assert m[v]["lightfm_normalization"].startswith("none")
    assert cfg["metadata_scale"] == 1.0 and cfg["fixed"]["num_threads"] == 1
    log = json.loads((L2C / "lightfm" / "train_log_final.json").read_text(encoding="utf-8"))
    assert log["interactions"] == {"users": 10024, "items": 1007, "likes": 57696}
    assert {r["seed"] for r in log["runs"]} == {0, 1, 2}


def test_lightfm_common_setting_and_embeddings(bundle):
    import run_l2c
    cfg, digest = run_l2c.load_frozen_config()
    lf = cfg["lightfm"]
    assert lf["common"] == lf["separately_tuned"]["LF1"]                   # the common setting is the one selected on raw
    man = json.loads((L2C / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert man["models"]["LF0"]["setting"] == man["models"]["LF1"]["setting"] == man["models"]["LF2"]["setting"]
    assert man["models"]["LF2"]["n_seeds"] == 3 and man["validation_answers_used_for_training"] is False
    for v in lf["variants"]:
        for s in lf["seeds_for_final"]:
            z = np.load(L2C / "lightfm" / "final_compact" / run_l2c.lf_name(v, lf["common"], s), allow_pickle=False)
            assert z["item_repr"].shape == (1007, lf["common"]["dim"]) and z["item_bias"].shape == (1007,)
            assert set(np.unique(bundle.user_ids)) == set(z["user_ids"].tolist()) and z["user_emb"].shape[0] == len(z["user_ids"])
            assert all(np.isfinite(z[k]).all() for k in ("item_repr", "item_bias", "user_emb"))


def test_config_frozen_and_selected_on_validation_a_only():
    import run_l2c
    cfg, digest = run_l2c.load_frozen_config()
    assert len(digest) == 64 and cfg["inputs"] == run_l2c.input_hashes()
    for name in ("tuning_itemknn_A.csv", "tuning_rp3beta_A.csv", "tuning_slim_A.csv", "tuning_lightfm_A.csv"):
        assert set(pd.read_csv(L2C / name)["split"]) == {"A"}
    knn = pd.read_csv(L2C / "tuning_itemknn_A.csv")
    b = run_l2c.best(knn)
    assert (b["asym"], int(b["topk"]), b["shrink"]) == (cfg["item_knn"]["asym"], cfg["item_knn"]["topk"], cfg["item_knn"]["shrink"])
    rp = run_l2c.best(pd.read_csv(L2C / "tuning_rp3beta_A.csv"))
    assert (rp["alpha"], rp["beta"], int(rp["topk"])) == (cfg["rp3beta"]["alpha"], cfg["rp3beta"]["beta"], cfg["rp3beta"]["topk"])
    lf = pd.read_csv(L2C / "tuning_lightfm_A.csv")
    c = run_l2c.best(lf[lf.variant == "LF1"])
    assert {"loss": c["loss"], "dim": int(c["dim"]), "epochs": int(c["epochs"])} == cfg["lightfm"]["common"]
    assert len(cfg["primary_comparisons_holm"]) == 7 and "epoch_grid_note" in cfg["lightfm"]


def test_earlier_gates_untouched_and_outputs_match_manifest():
    man = json.loads((L2C / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert man["answers_of_test_split_read"] is False and man["test_evaluation_run"] is False
    assert man["reference_regression_max_abs_diff_vs_gate3"] < 1e-6
    for name, digest in man["deterministic_outputs_sha256"].items():
        assert p3data.sha256_bytes(L2C / name) == digest, name
    for folder in ("P3", "P3_L2", "P3_L2B"):
        prev = json.loads((p3data.ROOT / "results" / folder / "experiment_manifest.json").read_text(encoding="utf-8"))
        for name, digest in prev["deterministic_outputs_sha256"].items():
            assert p3data.sha256_bytes(p3data.ROOT / "results" / folder / name) == digest, f"{folder}/{name}"
