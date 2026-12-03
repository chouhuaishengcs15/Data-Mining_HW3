"""L2-A: EASE, KG-PPR, text cards / embeddings, frozen L2 config."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import collaborative
import content
import ease
import kg
import p3data
import textcards

P3 = Path(__file__).resolve().parents[1]
L2 = p3data.ROOT / "results" / "P3_L2"


# ----------------------------------------------------------------------------- EASE
def test_ease_matches_the_closed_form_on_a_toy_matrix():
    R = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 1]], float)
    G, lam = ease.gram(sp.csr_matrix(R)), 0.5
    B = ease.fit(G, lam)
    P = np.linalg.inv(R.T @ R + lam * np.eye(5))
    ref = -P / np.diag(P)
    np.fill_diagonal(ref, 0)
    assert np.allclose(B, ref, atol=1e-12) and np.all(np.diag(B) == 0)
    # optimality of each column under the zero-diagonal constraint: (G + lam I) B_j - G_j is non-zero only at j
    resid = (G + lam * np.eye(5)) @ B - G
    assert np.allclose(resid - np.diag(np.diag(resid)), 0, atol=1e-10)
    # user 1 liked items 0, 1, 2: score = sum of those rows of B
    assert np.allclose(ease.ease_scores(B, np.array([0, 1, 2]), np.array([3, 4])), B[[0, 1, 2]][:, [3, 4]].sum(axis=0))


def test_ease_rejects_non_positive_lambda_and_uses_the_item_cf_matrix(bundle):
    with pytest.raises(ValueError):
        ease.fit(np.eye(3), 0)
    R, _ = collaborative.build_interactions(p3data.load_history(), bundle.all_ids)
    G = ease.gram(R)
    assert G.shape == (1007, 1007) and np.trace(G) == R.nnz == 57696
    B = ease.fit(G, 300)
    assert np.isfinite(B).all() and np.all(np.diag(B) == 0)


# ----------------------------------------------------------------------------- KG-PPR
def _toy_graph():
    t = pd.DataFrame([("wine:1", "r", "a:x"), ("wine:2", "r", "a:x"), ("wine:2", "r", "a:y"), ("wine:3", "r", "a:y"),
                      ("wine:4", "r", "a:z")], columns=["head", "relation", "tail"])
    return kg.Graph(t, np.array([1, 2, 3, 4, 5]))        # wine 5 has no triple -> dangling node


def test_ppr_equals_the_exact_solution_and_handles_dangling_nodes():
    g = _toy_graph()
    T, dangling = g.transition()
    assert dangling.sum() == 1 and np.allclose(np.asarray(T.sum(axis=0)).ravel()[~dangling], 1)
    n, d = len(g.nodes), 0.85
    seeds = np.zeros((n, 2))
    seeds[0, 0] = 1.0                 # seed = wine 1
    seeds[[0, 4], 1] = 0.5            # seeds = wine 1 and the dangling wine 5
    P, it, delta = kg.ppr(T, dangling, seeds, d)
    assert delta < kg.TOL and it < kg.MAX_ITER and np.allclose(P.sum(axis=0), 1) and (P >= 0).all()
    Td = T.toarray()
    for k in range(2):                # exact: p = d (T + s 1_dangling^T) p + (1 - d) s
        M = Td + np.outer(seeds[:, k], dangling.astype(float))
        exact = np.linalg.solve(np.eye(n) - d * M, (1 - d) * seeds[:, k])
        assert np.allclose(P[:, k], exact, atol=1e-8)
    assert P[g.index["wine:4"], 0] == 0          # a different component gets nothing
    with pytest.raises(ValueError):
        kg.ppr(T, dangling, seeds, 1.0)


def test_ppr_is_linear_in_the_seeds_so_averaging_single_seed_rows_is_exact():
    g = _toy_graph()
    T, dangling = g.transition()
    W, info = kg.wine_ppr_matrix(g, 0.5)
    s = np.zeros((len(g.nodes), 1))
    s[[0, 2], 0] = 0.5
    P, _, _ = kg.ppr(T, dangling, s, 0.5)
    assert np.allclose(kg.kg_scores(W, np.array([0, 2]), np.arange(5)), P[:5, 0], atol=1e-9)
    assert abs(info["column_sum_min"] - 1) < 1e-9


@pytest.fixture(scope="module")
def graphs(bundle):
    return {v: kg.Graph(kg.load_triples(v), bundle.all_ids) for v in ("raw", "processed")}


def test_graphs_map_every_wine_and_contain_no_users_or_interactions(bundle, graphs):
    for v, g in graphs.items():
        assert g.nodes[: g.n_wines] == [kg.wine_node(w) for w in bundle.all_ids]
        assert (g.degree == 0).sum() == 0 and (g.A != g.A.T).nnz == 0
        kinds = {n.split(":", 1)[0] for n in g.nodes}
        assert "user" not in kinds and "rating" not in kinds
        assert set(g.triples["relation"]) <= {"has_type", "has_style", "has_elaborate", "blend_family", "made_from", "pairs_with",
                                              "abv_level", "has_abv", "made_by", "from_region", "from_country", "in_country",
                                              "located_in", "in_food_group"}
    raw_kinds = {n.split(":", 1)[0] for n in graphs["raw"].nodes}
    proc_kinds = {n.split(":", 1)[0] for n in graphs["processed"].nodes}
    assert raw_kinds == {"wine", "type", "elaborate", "grape", "food", "abv", "country", "region", "winery"}
    assert {"foodgroup", "blend", "style"} <= proc_kinds and not {"foodgroup", "blend", "style"} & raw_kinds
    assert len(graphs["processed"].triples) == 12053          # P2's file, unchanged
    # raw keeps the unprocessed values: 46 food names and exact ABV values
    assert sum(n.startswith("food:") for n in graphs["raw"].nodes) == 46
    assert sum(n.startswith("abv:") for n in graphs["raw"].nodes) > sum(n.startswith("abv:") for n in graphs["processed"].nodes) == 5


def test_real_graph_ppr_converges_and_scores_are_valid(bundle, graphs):
    for v, g in graphs.items():
        W, info = kg.wine_ppr_matrix(g, 0.5)
        assert info["last_l1_change"] < kg.TOL and abs(info["column_sum_min"] - 1) < 1e-9
        assert W.shape == (1007, 1007) and np.isfinite(W).all() and (W >= 0).all()
        s = kg.kg_scores(W, bundle.hist_rows[0], bundle.item_rows[bundle.valid[0]])
        assert s.shape == (bundle.valid[0].sum(),) and (s > 0).any()


def test_explanations_only_use_edges_that_exist(bundle, graphs):
    g = graphs["processed"]
    paths = kg.explain(g, bundle.hist[0], int(bundle.candidates(0)[0]), max_paths=50)
    for liked, path in paths:
        assert path[0] == kg.wine_node(liked) and path[-1] == kg.wine_node(bundle.candidates(0)[0])
        for a, b in zip(path, path[1:]):
            assert g.A[g.index[a], g.index[b]] == 1 and kg.relation_of(g, a, b) is not None


# ----------------------------------------------------------------------------- text cards
def test_cards_have_the_same_layout_and_no_interaction_statistics(bundle):
    raw, proc = textcards.raw_cards(), textcards.processed_cards()
    assert sorted(raw) == sorted(proc) == bundle.all_ids.tolist()
    heads = ["# ", "Type: ", "Grapes: ", "Origin: ", "Alcohol: ", "Pairs with: "]
    for cards in (raw, proc):
        for c in cards.values():
            lines = c.split("\n")
            assert len(lines) == 6 and all(l.startswith(h) for l, h in zip(lines, heads))
            assert "Before 2020" not in c and "WineID" not in c and "likes" not in c and "ratings" not in c


def test_processed_card_is_p2s_card_minus_statistics_and_id_tag():
    from wine_kg import load_cards
    p2, mine = load_cards(), textcards.processed_cards()
    for w in (100001, 100005, 111431):
        ref = p2[w].split("\n")
        assert ref[-1].startswith("Before 2020") and ref[0].endswith(f"(WineID {w})")
        assert mine[w].split("\n")[1:] == ref[1:-1]
        assert mine[w].split("\n")[0] == ref[0].replace(f" (WineID {w})", "")


def test_embeddings_are_aligned_normalized_and_tied_to_the_card_text(bundle, monkeypatch):
    meta = textcards.load_meta()
    assert meta["model"] == "intfloat/e5-small-v2" and len(meta["revision"]) == 40 and meta["prefix"] == "query: "
    for v in textcards.VARIANTS:
        X = textcards.load_embeddings(v, bundle.all_ids)
        assert X.shape == (1007, 384) and np.allclose(np.linalg.norm(X, axis=1), 1)
        assert meta["variants"][v]["cards_truncated"] == 0
        assert (L2 / "text" / f"cards_{v}.jsonl").read_text(encoding="utf-8") == textcards.cards_text(textcards.build_cards(v))
        s = content.content_scores(X, bundle.hist_rows[0], bundle.item_rows[bundle.valid[0]])
        assert np.isfinite(s).all() and s.max() <= 1 + 1e-9
    monkeypatch.setattr(textcards, "build_cards", lambda v: {1: "different text"})
    with pytest.raises(RuntimeError):
        textcards.load_embeddings("raw", bundle.all_ids)


# ----------------------------------------------------------------------------- protocol
@pytest.mark.parametrize("name", ["ease.py", "kg.py", "textcards.py", "text_encode.py"])
def test_new_scoring_modules_never_touch_answers(name):
    tree = ast.parse((P3 / name).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
            {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert "load_answers" not in names and "evaluate" not in names and "load_questions" not in names


def test_run_l2_installs_the_guard():
    code = (f"import sys; sys.dont_write_bytecode=True; sys.path.insert(0, r'{P3}'); import run_l2\n"
            f"try:\n    open(r'{p3data.DATASET / 'test_questions.jsonl'}'.replace('questions', 'answers'))\n    print('OPENED')\n"
            "except PermissionError:\n    print('BLOCKED')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=p3data.ROOT)
    assert out.stdout.strip().endswith("BLOCKED"), out.stdout + out.stderr


def test_l2_config_is_frozen_and_selected_on_validation_a_only():
    import run_l2
    cfg, digest = run_l2.load_frozen_config()
    assert len(digest) == 64 and cfg["inputs"] == run_l2.input_hashes()
    tun = pd.read_csv(L2 / "tuning_validation_A.csv")
    grid = pd.read_csv(L2 / "fusion_grid_search_A.csv")
    assert set(tun["split"]) == {"A"} and set(grid["split"]) == {"A"}
    e = tun[tun.family == "EASE"]
    assert cfg["ease"]["lambda"] == int(run_l2.best_row(e, "value")["value"]) == int(e.loc[e["NDCG@10"].idxmax(), "value"])
    k = tun[tun.family == "KG-PPR"].groupby("value")["NDCG@10"].mean()
    assert cfg["kg_ppr"]["strict_common_damping"] == float(k.idxmax())
    assert cfg["gate1"]["config_sha256"] == p3data.sha256_bytes(p3data.RESULTS / "candidate_config.json")


def test_gate1_results_are_untouched_and_reproduced():
    man = json.loads((L2 / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert man["gate1_regression_max_abs_diff"] < 1e-6
    assert man["answers_of_test_split_read"] is False and man["test_evaluation_run"] is False
    g1 = json.loads((p3data.RESULTS / "experiment_manifest.json").read_text(encoding="utf-8"))
    for name, digest in g1["deterministic_outputs_sha256"].items():
        assert p3data.sha256_bytes(p3data.RESULTS / name) == digest, name


def test_strict_pairs_share_every_setting(bundle):
    man = json.loads((L2 / "experiment_manifest.json").read_text(encoding="utf-8"))["models"]
    for a, b in (("KGPPR_Raw", "KGPPR_Processed"), ("Text_Raw", "Text_Processed"), ("HybKG_Raw", "HybKG_Processed"),
                 ("HybText_Raw", "HybText_Processed"), ("HybKGc_Raw", "HybKGc_Processed"), ("HybTextc_Raw", "HybTextc_Processed")):
        assert man[a]["setting"] == man[b]["setting"] and man[a]["family"] == man[b]["family"]
        assert (man[a]["variant"], man[b]["variant"]) == ("raw", "processed")
