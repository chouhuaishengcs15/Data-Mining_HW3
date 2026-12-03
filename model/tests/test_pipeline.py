"""Checks on the real data: mappings, complete rankings, controlled comparison, determinism."""
import numpy as np
import pytest

import collaborative
import content
import evaluate
import hybrid
import predict
import tune

W = (2, 6, 2)   # any fixed weights; the frozen config is read separately where needed


def test_every_candidate_maps_to_feature_and_cf_rows(bundle, ctx):
    for v in ("raw", "processed"):
        assert ctx["feats"][v].shape[0] == len(bundle.all_ids) == ctx["S"].shape[0] == ctx["S"].shape[1]
    assert np.array_equal(bundle.all_ids[bundle.item_rows], bundle.items)
    assert all(np.array_equal(bundle.all_ids[h], np.array(q)) for h, q in zip(bundle.hist_rows, bundle.hist))


def test_ground_truth_is_a_candidate(bundle):
    ans = evaluate.load_val_answer_cols(bundle)
    assert bundle.valid[np.arange(bundle.n), ans].all()


def test_history_never_among_candidates(bundle):
    col = {w: j for j, w in enumerate(bundle.items)}
    for i, h in enumerate(bundle.hist):
        assert not any(bundle.valid[i, col[w]] for w in h if w in col)


def test_all_scores_finite(ctx):
    for name, m in {**ctx["raw"], **ctx["norm"]}.items():
        assert np.isfinite(m).all(), name
    for m in ctx["norm"].values():
        assert m.min() >= 0 and m.max() <= 1


def test_rankings_are_complete_permutations_of_the_candidates(bundle, ctx):
    n = ctx["norm"]
    for v in ("raw", "processed"):
        S = hybrid.fuse(n[f"C_{v}"], n["F"], n["P"], W)
        order, nv = hybrid.order_matrix(S, bundle.valid)
        for i in range(bundle.n):
            ranked = bundle.items[order[i, :nv[i]]]
            assert len(ranked) == len(set(ranked.tolist()))                    # no duplicates
            assert np.array_equal(np.sort(ranked), bundle.candidates(i))       # nothing missing, nothing extra


def test_fast_rank_equals_rank_in_full_ranking(bundle, ctx):
    n = ctx["norm"]
    ans = evaluate.load_val_answer_cols(bundle, half="A")
    rows = bundle.half == "A"
    S = hybrid.fuse(n["C_processed"], n["F"], n["P"], W)
    fast = evaluate.ranks_from_scores(S, bundle.valid, ans, rows)
    order, nv = hybrid.order_matrix(S, bundle.valid)
    idx = np.flatnonzero(rows)
    rankings = {bundle.qids[i]: bundle.items[order[i, :nv[i]]].tolist() for i in idx}
    answers = {bundle.qids[i]: int(bundle.items[ans[i]]) for i in idx}
    slow = evaluate.ranks_from_rankings(rankings, answers)
    assert [slow[bundle.qids[i]] for i in idx] == fast.tolist()
    # MostPop has many exact ties: the WineID rule must hold there too
    fast_p = evaluate.ranks_from_scores(ctx["raw"]["P"], bundle.valid, ans, rows)
    order, nv = hybrid.order_matrix(ctx["raw"]["P"], bundle.valid)
    slow_p = [bundle.items[order[i, :nv[i]]].tolist().index(answers[bundle.qids[i]]) + 1 for i in idx]
    assert slow_p == fast_p.tolist()


def test_single_question_api_matches_batch(bundle, ctx):
    n = ctx["norm"]
    S = hybrid.fuse(n["C_processed"], n["F"], n["P"], W)
    order, nv = hybrid.order_matrix(S, bundle.valid)
    rec = predict.HybridRecommender.build("processed", W, S=ctx["S"])
    for i in list(range(0, bundle.n, 97)):
        ranked, scores = rec.recommend(bundle.hist[i], bundle.candidates(i))
        assert np.array_equal(ranked, bundle.items[order[i, :nv[i]]])
        assert np.isfinite(scores).all() and (np.diff(scores) <= 0).all()


def test_profile_matches_p2_user_profile(bundle, ctx):
    from wine_kg import load_item_features, user_profile
    X32, ids, _ = load_item_features("processed")
    for i in (0, 11, 222):
        ref = user_profile(bundle.hist[i], X32, ids)
        mine = content.user_profile(ctx["feats"]["processed"], bundle.hist_rows[i])
        assert mine == pytest.approx(ref, abs=1e-6)


def test_cf_matrix_shape_and_values(bundle, ctx):
    from p3data import load_history
    R, users = collaborative.build_interactions(load_history(), bundle.all_ids)
    assert R.shape == (10024, 1007) and R.nnz == 57696 and set(np.unique(R.data)) == {1.0}
    S = ctx["S"]
    assert np.allclose(S, S.T) and S.min() >= 0 and S.max() <= 1 + 1e-9
    liked_cols = np.asarray(R.sum(axis=0)).ravel() > 0
    assert np.allclose(np.diag(S)[liked_cols], 1) and (S[~liked_cols] == 0).all()
    # the user's row of R is exactly the question's history
    urow = {u: k for k, u in enumerate(users)}
    for i in (0, 5, 4000):
        assert set(bundle.all_ids[R[urow[bundle.user_ids[i]]].indices]) == set(bundle.hist[i])


def test_popularity_uses_history_likes_only(bundle, ctx):
    from p3data import load_history
    h = load_history()
    likes = h[h["Liked"] == 1].groupby("WineID").size().reindex(bundle.items).fillna(0).to_numpy()
    assert np.array_equal(likes, bundle.likes)
    i = 3
    assert np.array_equal(ctx["raw"]["P"][i, bundle.valid[i]], np.log1p(likes)[bundle.valid[i]])


def test_controlled_comparison_changes_only_the_features(ctx):
    import run_validation
    cfg, _ = run_validation.load_frozen_config()
    assert cfg["strict_common_weights"]["int"][0] >= 1                         # alpha > 0
    assert sum(cfg["strict_common_weights"]["int"]) == 10
    assert cfg["strict_common_weights"]["applies_to"] == ["M0_Hybrid_Raw", "M1_Hybrid_Processed"]
    models = run_validation.build_models(ctx, cfg)
    n, w = ctx["norm"], tuple(cfg["strict_common_weights"]["int"])
    # M0 and M1 are rebuilt from the SAME F, P, weights and mask; only C differs
    assert np.array_equal(models["M0_Hybrid_Raw"][0], hybrid.fuse(n["C_raw"], n["F"], n["P"], w))
    assert np.array_equal(models["M1_Hybrid_Processed"][0], hybrid.fuse(n["C_processed"], n["F"], n["P"], w))
    assert not np.array_equal(n["C_raw"], n["C_processed"])
    assert ctx["feats"]["raw"].shape[1] == 1476 and ctx["feats"]["processed"].shape[1] == 1403


def test_frozen_config_hash_and_selection_rule(bundle, ctx):
    import pandas as pd
    import run_validation
    cfg, digest = run_validation.load_frozen_config()
    assert len(digest) == 64
    grid = pd.read_csv(run_validation.RESULTS / "validation_grid_search.csv")
    assert set(grid["split"]) == {"A"} and len(grid) == 66 * 3                 # no B numbers in the selection table
    raw = grid[grid["variant"] == "raw"]
    assert tune.select(raw, min_a=1)["int"] == cfg["strict_common_weights"]["int"]
    best = raw[raw["a"] >= 1].sort_values("NDCG@10", ascending=False).iloc[0]
    assert [best["a"], best["b"], best["c"]] == cfg["strict_common_weights"]["int"]


def test_repeated_runs_give_identical_rankings(bundle):
    import run_validation
    a, b = run_validation.prepare(), run_validation.prepare()
    for k in a["raw"]:
        assert np.array_equal(a["raw"][k], b["raw"][k]), k
    Sa = hybrid.fuse(a["norm"]["C_processed"], a["norm"]["F"], a["norm"]["P"], W)
    Sb = hybrid.fuse(b["norm"]["C_processed"], b["norm"]["F"], b["norm"]["P"], W)
    assert np.array_equal(hybrid.order_matrix(Sa, bundle.valid)[0], hybrid.order_matrix(Sb, bundle.valid)[0])


def test_similarity_cache_key_detects_changes(bundle):
    k1 = collaborative.cache_key("abc", bundle.all_ids)
    assert k1 == collaborative.cache_key("abc", bundle.all_ids)
    assert k1 != collaborative.cache_key("abd", bundle.all_ids)
    assert k1 != collaborative.cache_key("abc", bundle.all_ids[:-1])
