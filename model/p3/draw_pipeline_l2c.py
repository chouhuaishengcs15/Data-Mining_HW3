"""Draw results/P3_L2C/method_architecture_l2c.svg: LightFM hybrid and the item-item CF family.

Usage (repo root):  python model/p3/draw_pipeline_l2c.py
"""
import json

from draw_pipeline import MUTED, arrow, box, label
from p3data import ROOT

RES = ROOT / "results" / "P3_L2C"


def main():
    cfg = json.loads((RES / "candidate_config.json").read_text(encoding="utf-8"))
    lf, k, r, s = cfg["lightfm"]["common"], cfg["item_knn"], cfg["rp3beta"], cfg["slim_elasticnet"]
    W, H, h = 1250, 600, 74
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         label(24, 30, "P3 L2-C: learnable hybrid (LightFM) and item-item collaborative models", 17),
         label(24, 62, "A  LIGHTFM: wine embedding = sum of the embeddings of its features, learned from history likes", 12, 600, MUTED),
         box(24, 80, 230, h, "data", "P1 history.csv", ["57,696 likes, 10,024 users", "the only training signal"]),
         box(24, 176, 230, h, "data", "Item feature matrix", ["[ identity | metadata ], 1,007 rows", "passed as is, no re-normalization"]),
         box(290, 176, 250, h, "offline", "Three variants, same settings", ["LF0: identity only", "LF1: + P2 raw   |   LF2: + P2 processed"]),
         box(576, 128, 230, h, "branch", "Feature embeddings", [f"{lf['loss'].upper()} loss, dim {lf['dim']}, {lf['epochs']} epochs",
                                                               "wine vector = sum over its features"]),
         box(842, 128, 190, h, "fuse", "Score", ["user vector . wine vector", "+ wine bias"]),
         box(1068, 128, 158, h, "out", "Ranking", ["score descending", "ties: WineID*"]),
         arrow(254, 117, 574, 150), arrow(254, 213, 288, 213), arrow(540, 213, 574, 180),
         arrow(806, 165, 840, 165), arrow(1032, 165, 1066, 165),
         label(24, 300, "B  ITEM-ITEM COLLABORATIVE MODELS: one weight matrix W, score(u, i) = sum of W[j, i] over the wines j that u liked", 12, 600, MUTED),
         box(24, 320, 230, h, "data", "Binary like matrix R", ["10,024 x 1,007", "same matrix for every model"]),
         box(290, 320, 220, h, "branch", "Item-KNN (tuned)", [f"asym. cosine a={k['asym']:g}", f"top-{k['topk']}, shrink {k['shrink']:g}"]),
         box(528, 320, 220, h, "branch", "RP3beta", [f"3-step walk on user-item graph", f"alpha {r['alpha']:g}, beta {r['beta']:g}, top-{r['topk']}"]),
         box(766, 320, 220, h, "branch", "SLIM-ElasticNet", ["sparse, non-negative W", f"alpha {s['alpha']:g}, l1 ratio {s['l1_ratio']:g}"]),
         box(1004, 320, 222, h, "branch", "EASE (Gate 2)", ["dense closed form", f"lambda {cfg['ease_lambda_from_gate2']}"]),
         arrow(254, 357, 288, 357),
         box(290, 440, 936, 74, "eval", "Common to every model",
             ["same history, candidates and ranking rule as Gate 1-3; settings chosen on Validation A, frozen, then Validation B",
              "LightFM: 3 seeds, metrics averaged; 7 primary comparisons fixed in advance and Holm-corrected"]),
         label(24, 456, "No model here uses wine metadata", 12, 400, MUTED), label(24, 474, "except LightFM LF1 / LF2.", 12, 400, MUTED),
         label(24, 498, "RP3beta walks the user-item graph;", 12, 400, MUTED), label(24, 516, "it is not the KG-PPR of L2-A.", 12, 400, MUTED),
         label(24, 560, "* provisional tie rule until P4 publishes the shared evaluator.", 12, 400, MUTED), "</svg>"]
    (RES / "method_architecture_l2c.svg").write_text("\n".join(p) + "\n", encoding="utf-8", newline="\n")
    print("wrote results/P3_L2C/method_architecture_l2c.svg")


if __name__ == "__main__":
    main()
