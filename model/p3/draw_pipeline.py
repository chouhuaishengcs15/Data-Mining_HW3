"""Draw results/P3/method_pipeline.svg (plain SVG, no dependencies).

Usage (repo root):  python model/p3/draw_pipeline.py
"""
import json
import math

from p3data import RESULTS

INK, MUTED, LINE = "#1f2933", "#52606d", "#7b8794"
FILL = {"data": "#eef2f7", "offline": "#e6f0fa", "branch": "#e8f3ec", "fuse": "#fdf3e1", "out": "#f4ecf7", "eval": "#f7f7f7"}
STROKE = {"data": "#9aa5b1", "offline": "#4a7fb5", "branch": "#4f9a6a", "fuse": "#c98a1b", "out": "#8e5aa8", "eval": "#9aa5b1"}


def box(x, y, w, h, kind, title, lines=()):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{FILL[kind]}" stroke="{STROKE[kind]}" stroke-width="1.5"/>',
           f'<text x="{x + w / 2}" y="{y + 22}" text-anchor="middle" font-size="14" font-weight="600" fill="{INK}">{title}</text>']
    for k, line in enumerate(lines):
        out.append(f'<text x="{x + w / 2}" y="{y + 42 + 17 * k}" text-anchor="middle" font-size="12" fill="{MUTED}">{line}</text>')
    return "\n".join(out)


def arrow(x1, y1, x2, y2, dashed=False):
    """Line with an explicit triangular head (no SVG markers, so every renderer draws it)."""
    ang = math.atan2(y2 - y1, x2 - x1)
    bx, by = x2 - 9 * math.cos(ang), y2 - 9 * math.sin(ang)
    px, py = 4 * math.sin(ang), -4 * math.cos(ang)
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{LINE}" stroke-width="1.5"{dash}/>'
            f'<polygon points="{x2},{y2} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" fill="{LINE}"/>')


def label(x, y, text, size=13, weight=600, fill=INK):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}">{text}</text>'


def main():
    cfg = json.loads((RESULTS / "candidate_config.json").read_text(encoding="utf-8"))
    w = cfg["strict_common_weights"]
    wtxt = f"&#945;={w['alpha']:.1f}, &#946;={w['beta']:.1f}, &#947;={w['gamma']:.1f}"
    W, H = 1250, 520
    y1, y2, y3, h = 100, 210, 320, 74
    c1, c2, c3 = y1 + h / 2, y2 + h / 2, y3 + h / 2
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         label(24, 30, "P3-V1 fixed-weight hybrid recommender (validation phase)", 17),
         label(24, 62, "OFFLINE: built once, from data before 2020 only", 12, 600, MUTED),
         label(514, 62, "PER QUESTION: one user, about 900 candidate wines", 12, 600, MUTED),
         label(514, 82, "input: history H (liked wines) and candidates = catalog minus wines already rated", 12, 400, MUTED),
         # column 1: data
         box(24, y1, 210, h, "data", "P2 item features X", ["raw 1,007 x 1,476", "processed 1,007 x 1,403"]),
         box(24, y2, 210, h, "data", "P1 history.csv", ["105,143 ratings, 2012-2019", "liked = rating &#8805; 4"]),
         box(24, y3, 210, h, "data", "P1 catalog.csv", ["911 wines, HistoryLikes", "head / tail group"]),
         # column 2: offline structure
         box(274, y2, 200, h, "offline", "Item-item similarity S", ["R: 10,024 x 1,007 binary likes", "S = cosine of item columns"]),
         # column 3: branches
         box(514, y1, 240, h, "branch", "C: content", ["profile = L2(mean x over H)", "cosine(profile, candidate x)"]),
         box(514, y2, 240, h, "branch", "F: item-based CF", ["mean of S[j, i] over j in H", "no training"]),
         box(514, y3, 240, h, "branch", "P: popularity", ["log(1 + HistoryLikes)", "same for every user"]),
         # columns 4-5
         box(790, y2, 210, h, "fuse", "Min-max per branch", ["over the question's candidates", "flat branch: all zeros"]),
         box(1036, y2, 190, h, "fuse", "Weighted fusion", ["&#945;&#183;C + &#946;&#183;F + &#947;&#183;P", wtxt]),
         box(1036, y3, 190, h, "out", "Full ranking, top-10", ["score descending", "ties: WineID ascending*"]),
         box(790, 430, 436, 74, "eval", "Evaluation (separate module)",
             ["validation answers only: HR@10, NDCG@10, MRR", "weights frozen on Validation A before Validation B is scored"]),
         arrow(234, c1, 512, c1), arrow(234, c2, 272, c2), arrow(474, c2, 512, c2), arrow(234, c3, 512, c3),
         arrow(754, c1, 788, c2 - 14), arrow(754, c2, 788, c2), arrow(754, c3, 788, c2 + 14),
         arrow(1000, c2, 1034, c2), arrow(1131, y2 + h, 1131, y3 - 2), arrow(1131, y3 + h, 1131, 428, dashed=True),
         label(24, 452, "* provisional tie rule until P4 publishes the shared evaluator.", 12, 400, MUTED),
         label(24, 472, "Raw vs processed comparison: only X changes; S, P, weights, candidates and ranking rule stay fixed.", 12, 400, MUTED),
         label(24, 492, "The exclude list is used only to mask candidates, never as a preference signal.", 12, 400, MUTED),
         "</svg>"]
    (RESULTS / "method_pipeline.svg").write_text("\n".join(p) + "\n", encoding="utf-8", newline="\n")
    print("wrote results/P3/method_pipeline.svg")


if __name__ == "__main__":
    main()
