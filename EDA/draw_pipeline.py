"""Draw the P2 data-processing flow chart -> results/EDA/fig7_processing_pipeline.png

Usage (repo root):  python EDA/draw_pipeline.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "EDA" / "fig7_processing_pipeline.png"
BLUE, ORANGE, GRAY, INK = "#2a78d6", "#eb6834", "#8a8984", "#2b2b2a"
FILL_IN, FILL_STEP, FILL_OUT = "#eef4fc", "#ffffff", "#fdf0ea"


def box(ax, x, y, w, h, title, body, edge, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                lw=1.2, ec=edge, fc=fill))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=8, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=6.5, color=INK, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.1, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1.06)
    ax.axis("off")
    ax.text(0.0, 1.05, "Built in advance (once, from data before 2020 only; 0.3 s CPU, no LLM)",
            fontsize=8, color=BLUE, weight="bold", va="top")

    # column 1: inputs
    box(ax, 0.0, 0.62, 0.19, 0.3, "wines.csv", "1,007 wines, 12 cols\n(P1 removed Body,\nAcidity, Vintages)", BLUE, FILL_IN)
    box(ax, 0.0, 0.22, 0.19, 0.3, "history.csv", "105,143 ratings\nbefore 2020\n(+ catalog.csv)", BLUE, FILL_IN)
    # column 2: steps
    box(ax, 0.25, 0.62, 0.22, 0.3, "1  Normalize", "foods: 46 -> 37 values\n+ 8 food groups\nElaborate -> style + blend\nABV -> 5 levels", INK, FILL_STEP)
    box(ax, 0.25, 0.22, 0.22, 0.3, "History stats", "per wine: ratings,\nlikes, like rate,\nmean rating", INK, FILL_STEP)
    # column 3: representations
    box(ax, 0.53, 0.72, 0.22, 0.24, "2  Knowledge graph", "12.1k triples, 11 relations\nwine -> grape, region, ...\nregion -> country", INK, FILL_STEP)
    box(ax, 0.53, 0.42, 0.22, 0.26, "3  Feature vectors", "field-balanced multi-hot\nx IDF x field weight\nL2-normalized (1,403 dims)", INK, FILL_STEP)
    box(ax, 0.53, 0.08, 0.22, 0.28, "4  Knowledge cards", "template text per wine\n(~50 words, every line\nfrom the data)", INK, FILL_STEP)
    # column 4: outputs
    box(ax, 0.81, 0.42, 0.19, 0.54, "EDA/processed/", "kg_triples.tsv\nitem_features_*.npz\nwine_cards.jsonl\nwines_normalized.csv\nitem_stats.csv\n\n-> P3 main model\n-> P4 same inputs,\n    raw vs processed", ORANGE, FILL_OUT)
    box(ax, 0.81, 0.08, 0.19, 0.28, "Each question", "history (liked IDs)\n-> user profile\n= mean item vector\n-> score candidates", ORANGE, FILL_OUT)

    arrow(ax, 0.19, 0.77, 0.25, 0.77)
    arrow(ax, 0.19, 0.37, 0.25, 0.37)
    arrow(ax, 0.47, 0.80, 0.53, 0.84)
    arrow(ax, 0.47, 0.74, 0.53, 0.55)
    arrow(ax, 0.47, 0.68, 0.53, 0.25)
    arrow(ax, 0.47, 0.33, 0.53, 0.20)
    arrow(ax, 0.75, 0.84, 0.81, 0.84)
    arrow(ax, 0.75, 0.55, 0.81, 0.55)
    arrow(ax, 0.75, 0.22, 0.81, 0.50)
    arrow(ax, 0.905, 0.42, 0.905, 0.36)
    ax.text(0.81, 0.025, "At each recommendation", fontsize=7.5, color=ORANGE, weight="bold")
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
