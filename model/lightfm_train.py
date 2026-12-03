"""Train LightFM (Kula 2015) on the history likes and export embeddings. No answers, no questions.

    LF-0  item features = identity only
    LF-1  item features = [identity | P2 raw features]
    LF-2  item features = [identity | P2 processed features]
    user features = identity (one embedding per UserID)

The item-feature matrix is built here by hand and passed straight to LightFM.fit_partial, which
does NOT normalize it. (LightFM only row-normalizes inside Dataset.build_item_features, which is
not used.) So the model sees exactly:
    identity block   1.0 on the wine's own column                         (row L2 norm 1)
    metadata block   P2's matrix as saved in EDA/processed/item_features_<variant>.npz, unchanged
                     (P2 already L2-normalizes each row; processed keeps its IDF and field weights)
Both blocks therefore have unit row norm for every wine, in both variants (METADATA_SCALE = 1).

Positives: every (user, wine) with Liked == 1 in data/dataset/history.csv, weight 1.
Single-threaded, fixed seed -> repeatable.

Runs in an isolated environment that has lightfm (the main pipeline does not need it):
    ~/.venvs/hw03-lightfm/bin/python model/lightfm_train.py --mode search
    ~/.venvs/hw03-lightfm/bin/python model/lightfm_train.py --mode final     # after run_l2c.py --stage A
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402

guard.install()

ROOT = HERE.parents[0]
OUT = ROOT / "results" / "P3_L2C" / "lightfm"
VARIANTS = {"LF0": None, "LF1": "raw", "LF2": "processed"}
LOSSES = ["warp", "bpr"]
DIMS = [16, 32, 64]
EPOCHS = [2, 5, 10, 30, 50]     # 2 and 5 were added once, see run_l2c.LF_EPOCH_NOTE
SEARCH_SEED = 0
FINAL_SEEDS = [0, 1, 2]
FIXED = {"learning_schedule": "adagrad", "learning_rate": 0.05, "item_alpha": 0.0, "user_alpha": 0.0,
         "max_sampled": 10, "num_threads": 1}
METADATA_SCALE = 1.0


def load_interactions(all_ids):
    """(csr [n_users, n_items] of likes, user ids). Reads only history.csv."""
    col = {int(w): j for j, w in enumerate(all_ids)}
    pairs = set()
    with open(ROOT / "data" / "dataset" / "history.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["Liked"]) == 1:
                pairs.add((int(r["UserID"]), int(r["WineID"])))
    with open(ROOT / "data" / "dataset" / "history.csv", encoding="utf-8", newline="") as f:
        users = sorted({int(r["UserID"]) for r in csv.DictReader(f)})
    urow = {u: i for i, u in enumerate(users)}
    p = sorted(pairs)
    M = sp.coo_matrix((np.ones(len(p), dtype=np.float32), ([urow[u] for u, _ in p], [col[w] for _, w in p])),
                      shape=(len(users), len(all_ids)))
    return M.tocsr(), np.array(users, dtype=np.int64)


def item_features(variant, n_items, all_ids):
    """(csr feature matrix, description). Identity block first."""
    eye = sp.identity(n_items, dtype=np.float32, format="csr")
    if VARIANTS[variant] is None:
        return eye, {"blocks": ["identity"], "shape": [n_items, n_items], "nnz": int(eye.nnz)}
    z = np.load(ROOT / "EDA" / "processed" / f"item_features_{VARIANTS[variant]}.npz", allow_pickle=False)
    if not np.array_equal(z["wine_ids"], all_ids):
        raise ValueError("feature rows are not aligned with the wine index")
    X = sp.csr_matrix(z["X"].astype(np.float32) * METADATA_SCALE)
    F = sp.hstack([eye, X], format="csr", dtype=np.float32)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    return F, {"blocks": ["identity", f"P2 {VARIANTS[variant]} features (as saved, x{METADATA_SCALE:g})"],
               "shape": list(F.shape), "nnz": int(F.nnz), "metadata_columns": int(X.shape[1]),
               "metadata_nnz_per_wine_mean": float(X.getnnz(axis=1).mean()),
               "metadata_row_l2_norm_min": float(norms.min()), "metadata_row_l2_norm_max": float(norms.max()),
               "metadata_value_min_nonzero": float(X.data.min()), "metadata_value_max": float(X.data.max()),
               "lightfm_normalization": "none (matrix passed directly to fit_partial)"}


def export(model, F, path):
    ib, iv = model.get_item_representations(features=F)
    ub, uv = model.get_user_representations()
    np.savez(path, item_repr=iv.astype(np.float32), item_bias=ib.astype(np.float32), user_emb=uv.astype(np.float32),
             user_bias=ub.astype(np.float32))
    h = hashlib.sha256()
    for a in (iv, ib, uv, ub):
        h.update(np.ascontiguousarray(a.astype(np.float32)).tobytes())
    return h.hexdigest()


def train(M, F, loss, dim, seed, snapshots, out_dir, tag):
    """Fit up to max(snapshots) epochs, exporting at each snapshot. Returns one record per snapshot."""
    from lightfm import LightFM
    model = LightFM(no_components=dim, loss=loss, random_state=seed,
                    **{k: v for k, v in FIXED.items() if k != "num_threads"})
    recs, done, spent = [], 0, 0.0
    for ep in sorted(snapshots):
        t = time.perf_counter()
        model.fit_partial(M, item_features=F, epochs=ep - done, num_threads=FIXED["num_threads"])
        spent += time.perf_counter() - t
        done = ep
        name = f"{tag}_{loss}_d{dim}_e{ep}_s{seed}.npz"
        digest = export(model, F, out_dir / name)
        recs.append({"file": name, "loss": loss, "dim": dim, "epochs": ep, "seed": seed, "train_seconds": spent,
                     "embeddings_sha256": digest})
    return recs


def main():
    ap = argparse.ArgumentParser(description="Train LightFM on the history likes (needs the optional lightfm environment).")
    ap.add_argument("--mode", choices=["search", "final"], required=True)
    args = ap.parse_args()
    import lightfm
    all_ids = np.load(ROOT / "EDA" / "processed" / "item_features_raw.npz", allow_pickle=False)["wine_ids"]
    M, users = load_interactions(all_ids)
    feats = {v: item_features(v, len(all_ids), all_ids) for v in VARIANTS}
    out_dir = OUT / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "user_ids.npy", users)
    log = {"mode": args.mode, "lightfm": lightfm.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
           "platform": platform.platform(), "fixed": FIXED, "metadata_scale": METADATA_SCALE,
           "interactions": {"users": int(M.shape[0]), "items": int(M.shape[1]), "likes": int(M.nnz)},
           "item_feature_matrices": {v: d for v, (_, d) in feats.items()},
           "user_features": "identity (LightFM default)", "runs": []}
    if args.mode == "search":
        jobs = [(v, loss, dim, SEARCH_SEED, EPOCHS) for v in VARIANTS for loss in LOSSES for dim in DIMS]
    else:
        req = json.loads((ROOT / "results" / "P3_L2C" / "candidate_config.json").read_text(encoding="utf-8"))["lightfm"]
        want = {(v, c["loss"], c["dim"], c["epochs"]) for v in VARIANTS for c in [req["common"]]}
        want |= {(v, c["loss"], c["dim"], c["epochs"]) for v, c in req["separately_tuned"].items()}
        jobs = [(v, loss, dim, s, [ep]) for (v, loss, dim, ep) in sorted(want) for s in FINAL_SEEDS]
    t0 = time.perf_counter()
    for v, loss, dim, seed, snaps in jobs:
        for r in train(M, feats[v][0], loss, dim, seed, snaps, out_dir, v):
            log["runs"].append({"variant": v, **r})
    log["total_seconds"] = time.perf_counter() - t0
    with open(OUT / f"train_log_{args.mode}.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(log, indent=1) + "\n")
    print(args.mode, "runs:", len(log["runs"]), "seconds:", round(log["total_seconds"], 1))


if __name__ == "__main__":
    main()
