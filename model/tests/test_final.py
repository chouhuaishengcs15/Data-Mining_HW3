"""L3: unified recommender API, ranking export, final tables."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import export_rankings
import p3data
import recommend
from p3data import load_questions

P3 = Path(__file__).resolve().parents[1]
FINAL = p3data.ROOT / "results" / "P3_Final"


@pytest.fixture(scope="module")
def questions():
    return load_questions("val")


def test_candidate_ids_are_catalog_minus_exclude(bundle, questions):
    for i in (0, 9, 4534):
        c = recommend.candidate_ids(questions[i])
        assert np.array_equal(c, bundle.candidates(i)) and not set(c.tolist()) & set(questions[i]["exclude"])


@pytest.mark.parametrize("name", list(recommend.CANDIDATES))
def test_every_candidate_model_returns_a_complete_ranking(name, questions):
    rec = recommend.build(name)
    for i in (0, 1234):
        q = questions[i]
        cand = recommend.candidate_ids(q)
        ranked, scores = rec.recommend(q["history"], cand)
        assert len(ranked) == len(cand) == len(set(ranked.tolist())) and set(ranked.tolist()) == set(cand.tolist())
        assert np.isfinite(scores).all() and (np.diff(scores) <= 0).all()
        tie = np.flatnonzero(np.diff(scores) == 0)                   # equal scores -> WineID ascending
        assert (ranked[tie] < ranked[tie + 1]).all()


def test_api_reproduces_the_saved_answer_ranks(bundle, questions):
    import evaluate
    ans = evaluate.load_val_answer_cols(bundle)
    saved = {}
    for folder in ("P3", "P3_L2", "P3_L2D"):
        d = pd.read_csv(p3data.ROOT / "results" / folder / "per_question_metrics.csv.gz")
        for m, g in d.groupby("model"):
            saved.setdefault(m, dict(zip(g["question_id"], g["ground_truth_rank"])))
    # The pure content models have many candidates with (mathematically) equal scores. Which of them comes first
    # then depends on floating-point rounding inside the BLAS library, so with a different numpy build (pip wheels
    # use OpenBLAS, the committed results were produced with Anaconda's build) a few percent of the Content_Raw
    # ranks move. Every other candidate model must reproduce the saved ranks exactly.
    tolerant = {"Content_Raw": 0.20, "Content_Processed": 0.05}
    for name, (_, _, gate_name, _) in recommend.CANDIDATES.items():
        rec = recommend.build(name)
        idx = range(0, bundle.n, 53 if name in tolerant else 503)
        same = []
        for i in idx:
            q = questions[i]
            ranked, _ = rec.recommend(q["history"], recommend.candidate_ids(q))
            same.append(ranked.tolist().index(int(bundle.items[ans[i]])) + 1 == saved[gate_name][q["question_id"]])
        assert 1 - np.mean(same) <= tolerant.get(name, 0.0), (name, int(len(same) - sum(same)), len(same))


def test_unknown_model_is_rejected():
    with pytest.raises(KeyError):
        recommend.build("NoSuchModel")


def test_export_schema_and_byte_determinism(tmp_path, questions):
    a = export_rankings.export("ItemCF", "val", tmp_path / "a", questions[:7])
    b = export_rankings.export("ItemCF", "val", tmp_path / "b", questions[:7])
    assert a["sha256"] == b["sha256"] and a["questions"] == 7
    with gzip.open(tmp_path / "a" / a["file"], "rt", encoding="utf-8") as f:
        lines = [json.loads(x) for x in f]
    for q, r in zip(questions[:7], lines):
        assert list(r) == ["question_id", "user_id", "model", "n_candidates", "ranked_wine_ids"]
        assert r["question_id"] == q["question_id"] and r["model"] == "ItemCF" and len(r["ranked_wine_ids"]) == r["n_candidates"]


def test_test_split_export_needs_explicit_approval(tmp_path):
    out = subprocess.run([sys.executable, str(P3 / "export_rankings.py"), "--model", "MostPop", "--split", "test", "--out", str(tmp_path)],
                         capture_output=True, text=True, cwd=p3data.ROOT)
    assert out.returncode != 0 and "PermissionError" in out.stderr and not list(tmp_path.iterdir())
    with pytest.raises(PermissionError):
        p3data.load_bundle("test")


def test_final_tables_and_candidates_are_consistent():
    cand = json.loads((FINAL / "final_candidates.json").read_text(encoding="utf-8"))
    assert "NOT locked" in cand["status"] and set(cand["models"]) == set(recommend.CANDIDATES)
    allm = pd.read_csv(FINAL / "all_models_validation.csv")
    assert set(allm["split"]) == {"A", "B"} and not allm.duplicated(["model", "split"]).any()
    b = allm[allm.split == "B"].set_index("model")
    for name, m in cand["models"].items():
        assert m["validation_B"]["NDCG@10"] == pytest.approx(b.loc[m["result_table_name"], "NDCG@10"], abs=1e-6)
    chk = json.loads((FINAL / "ranking_export_check.json").read_text(encoding="utf-8"))
    assert len(chk["models"]) == len(recommend.CANDIDATES) and all(m["all_checks_pass"] and m["lines"] == 4535 for m in chk["models"])
    aud = json.loads((FINAL / "audit.json").read_text(encoding="utf-8"))
    for g in aud["gates"].values():
        assert g["outputs_not_matching_manifest"] == [] and g["frozen_config_matches_its_sha256"]
        assert g["answers_of_test_split_read"] is False and g["test_evaluation_run"] is False
    assert aud["files_changed_relative_to_main"]["outside_model_and_results_P3"] == []
    assert aud["working_tree"]["those_differ_from_the_index_only_by_line_endings"] is True
