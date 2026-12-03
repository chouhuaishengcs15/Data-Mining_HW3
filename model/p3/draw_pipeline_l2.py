"""Draw results/P3_L2/method_pipeline_l2.svg: the three data representations side by side.

Usage (repo root):  python model/p3/draw_pipeline_l2.py
"""
import json

from draw_pipeline import arrow, box, label, MUTED
from p3data import ROOT

RES = ROOT / "results" / "P3_L2"


def main():
    cfg = json.loads((RES / "candidate_config.json").read_text(encoding="utf-8"))
    ks = json.loads((RES / "kg_stats.json").read_text(encoding="utf-8"))
    lam, d = cfg["ease"]["lambda"], cfg["kg_ppr"]["strict_common_damping"]
    W, H, h = 1250, 640, 74
    ys = [96, 206, 316, 426]
    xs = [24, 262, 520, 778, 1016]
    w = [210, 230, 230, 210, 210]
    cy = [y + h / 2 for y in ys]
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         label(24, 30, "P3 L2-A: three data representations, one evaluation protocol (validation phase)", 17)]
    for x, t in zip(xs, ["INPUT (before 2020 only)", "RAW variant", "PROCESSED variant", "OFFLINE structure", "PER QUESTION score"]):
        p.append(label(x, 74, t, 12, 600, MUTED))
    rows = [
        ("A  Feature", ["P1 wines.csv attributes", "(1,007 wines)"],
         ("One-hot of raw columns", ["1,007 x 1,476"]), ("P2 item features", ["normalized + hierarchy + IDF", "1,007 x 1,403"]),
         ("Item vectors X", ["rows L2-normalized"]), ("Content cosine", ["profile = L2(mean x over H)", "profile . x_candidate"])),
        ("B  Knowledge graph", ["same attributes", "as wine - attribute edges"],
         ("Raw graph", [f"{ks['raw']['nodes']:,} nodes, {ks['raw']['undirected_edges']:,} edges", "raw values, exact ABV"]),
         ("P2 kg_triples.tsv", [f"{ks['processed']['nodes']:,} nodes, {ks['processed']['undirected_edges']:,} edges",
                                "food group, region &#8594; country"]),
         ("Personalized PageRank", [f"random walk, damping {d}", "one vector per seed wine"]),
         ("KG-PPR", ["mean PPR mass from the", "liked wines to the candidate"])),
        ("C  Text card", ["same attributes", "as a 6-line text card"],
         ("Raw card", ["raw strings", "mean 63 tokens"]), ("P2 card (processed)", ["ABV level, food groups", "mean 85 tokens"]),
         ("Frozen e5-small-v2", ["mean pooling + L2, 384-d", "no fine-tuning, no LLM generation"]),
         ("Embedding cosine", ["profile = L2(mean e over H)", "profile . e_candidate"])),
        ("Interactions", ["P1 history.csv", "binary R: 10,024 x 1,007"],
         None, None, ("Item-CF cosine S / EASE B", [f"EASE: B from (R&#7488;R + {lam} I)&#8315;&#185;", "closed form, no iterations"]),
         ("Item-CF / EASE", ["mean S[j, i]  /  sum B[j, i]", "over the liked wines j"])),
    ]
    kinds = ["data", "offline", "offline", "branch", "fuse"]
    for r, (name, inp, raw, proc, off, score) in enumerate(rows):
        y = ys[r]
        p.append(box(xs[0], y, w[0], h, "data", name, inp))
        cells = [raw, proc, off, score]
        for c, cell in enumerate(cells, start=1):
            if cell:
                p.append(box(xs[c], y, w[c], h, kinds[c], cell[0], cell[1]))
        if raw:
            p += [arrow(xs[0] + w[0], cy[r], xs[1] - 2, cy[r]), arrow(xs[2] + w[2], cy[r], xs[3] - 2, cy[r]),
                  arrow(xs[1] + w[1], cy[r], xs[2] - 2, cy[r], dashed=True)]
        else:
            p.append(arrow(xs[0] + w[0], cy[r], xs[3] - 2, cy[r]))
        p.append(arrow(xs[3] + w[3], cy[r], xs[4] - 2, cy[r]))
    p += [box(520, 536, 706, 74, "eval", "Common to every model",
              ["same history H, same candidates (catalog minus rated wines), score descending / WineID ascending*",
               "hyperparameters chosen on Validation A, frozen, then HR@10 / NDCG@10 / MRR on Validation B"]),
          label(24, 548, "Dashed arrow: the raw / processed switch. Within one row the", 12, 400, MUTED),
          label(24, 566, "algorithm and its hyperparameters are identical for both variants.", 12, 400, MUTED),
          label(24, 590, "Rows A-C use wine metadata only; no row mixes in user interactions.", 12, 400, MUTED),
          label(24, 614, "* provisional tie rule until P4 publishes the shared evaluator.", 12, 400, MUTED), "</svg>"]
    (RES / "method_pipeline_l2.svg").write_text("\n".join(p) + "\n", encoding="utf-8", newline="\n")
    print("wrote results/P3_L2/method_pipeline_l2.svg")


if __name__ == "__main__":
    main()
