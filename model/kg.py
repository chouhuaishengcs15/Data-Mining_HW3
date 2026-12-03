"""Knowledge-graph recommendation by Personalized PageRank (KG-PPR). No training.

Two graphs, one algorithm:
    raw        wine - attribute edges built from P1 wines.csv exactly as the columns are
               (raw Elaborate string, raw Harmonize values, exact ABV, direct Country).
               No synonym merging, no extra groups, no hierarchy.
    processed  P2's EDA/processed/kg_triples.tsv as is (normalized foods, ABV level,
               blend family, food -> food group, winery -> region -> country).

Common conventions (identical for both graphs)
    nodes       one per entity string; wines are "wine:<WineID>"
    edges       every triple is one undirected edge of weight 1 (duplicates collapse)
    transition  random walk, T[v, u] = A[u, v] / degree(u)   (column-stochastic)
    restart     with probability 1 - damping, jump back to the seed distribution;
                a dangling node (degree 0) sends all its mass back to the seeds
    seeds       uniform over the wines the user liked before 2020
    solve       power iteration until the L1 change is below TOL (or MAX_ITER)
    score       stationary probability of the candidate wine node

PPR is linear in the seed distribution, so the vector for a user is the mean of
the single-wine vectors. They are computed once per graph as W[j, i] = PPR mass
that seed wine j puts on wine i, and a request only averages rows of W.

Neither graph contains users or interactions.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from p3data import ROOT, load_wines  # also sets sys.path for the P2 module

from wine_kg import load_kg  # noqa: E402

DAMPINGS = [0.5, 0.75, 0.85, 0.95]
TOL = 1e-10
MAX_ITER = 1000
PARAMS = {"edges": "undirected, weight 1 per distinct triple", "transition": "column-stochastic random walk",
          "dangling": "mass returns to the seed distribution", "seeds": "uniform over liked wines",
          "tol_l1": TOL, "max_iter": MAX_ITER, "dtype": "float64"}
RAW_RELATIONS = {  # relation -> (entity kind, values of one wines.csv row)
    "has_type": ("type", lambda w: [w.Type]),
    "has_elaborate": ("elaborate", lambda w: [w.Elaborate]),
    "made_from": ("grape", lambda w: list(w.Grapes)),
    "pairs_with": ("food", lambda w: list(w.Harmonize)),
    "has_abv": ("abv", lambda w: [str(w.ABV)]),
    "from_country": ("country", lambda w: [w.Country]),
    "from_region": ("region", lambda w: [w.RegionID]),
    "made_by": ("winery", lambda w: [w.WineryID]),
}


def wine_node(wine_id):
    return f"wine:{int(wine_id)}"


def raw_triples(wines=None):
    """Wine-attribute triples straight from the P1 columns (no processing)."""
    w = load_wines() if wines is None else wines
    t = [(wine_node(r.WineID), rel, f"{kind}:{v}")
         for r in w.sort_values("WineID").itertuples(index=False)
         for rel, (kind, get) in RAW_RELATIONS.items() for v in get(r)]
    return pd.DataFrame(t, columns=["head", "relation", "tail"]).drop_duplicates().reset_index(drop=True)


def processed_triples():
    """P2's knowledge graph, unchanged."""
    return load_kg()


def load_triples(variant):
    if variant == "raw":
        return raw_triples()
    if variant == "processed":
        return processed_triples()
    raise ValueError("variant must be 'raw' or 'processed'")


class Graph:
    """Undirected graph over the entities of a triple table."""

    def __init__(self, triples, all_ids):
        self.triples = triples
        wines = [wine_node(w) for w in all_ids]
        others = sorted((set(triples["head"]) | set(triples["tail"])) - set(wines))
        self.nodes = wines + others                      # wine nodes first, in all_ids order
        self.index = {n: i for i, n in enumerate(self.nodes)}
        self.n_wines = len(wines)
        h = triples["head"].map(self.index).to_numpy()
        t = triples["tail"].map(self.index).to_numpy()
        n = len(self.nodes)
        A = sp.coo_matrix((np.ones(len(h)), (h, t)), shape=(n, n)).tocsr()
        A = A + A.T
        A.data[:] = 1.0                                  # one edge per connected pair
        A.setdiag(0)
        A.eliminate_zeros()
        self.A = A.tocsr()
        self.degree = np.asarray(self.A.sum(axis=1)).ravel()

    def transition(self):
        """(column-stochastic T as csr, dangling mask)."""
        dangling = self.degree == 0
        inv = np.divide(1.0, self.degree, out=np.zeros_like(self.degree), where=~dangling)
        return (self.A @ sp.diags(inv)).tocsr(), dangling

    def stats(self):
        kind = pd.Series([n.split(":", 1)[0] for n in self.nodes])
        deg = pd.Series(self.degree)
        q = lambda s: {"min": int(s.min()), "p50": float(s.median()), "mean": float(s.mean()),  # noqa: E731
                       "p90": float(s.quantile(0.9)), "max": int(s.max())}
        n_comp, _ = sp.csgraph.connected_components(self.A, directed=False)
        return {"nodes": len(self.nodes), "undirected_edges": int(self.A.nnz // 2),
                "triples": int(len(self.triples)), "relations": self.triples["relation"].value_counts().to_dict(),
                "nodes_by_kind": kind.value_counts().to_dict(), "dangling_nodes": int((self.degree == 0).sum()),
                "connected_components": int(n_comp), "degree_all": q(deg),
                "degree_wine": q(deg[: self.n_wines]), "degree_attribute": q(deg[self.n_wines:]),
                "degree_by_kind_mean": deg.groupby(kind).mean().round(3).to_dict()}


def ppr(T, dangling, seeds, damping, tol=TOL, max_iter=MAX_ITER):
    """Personalized PageRank for several seed distributions at once.

    seeds: [n_nodes, k], each column a probability distribution. Returns (P, iterations, last L1 change).
    """
    if not 0 < damping < 1:
        raise ValueError("damping must be in (0, 1)")
    P = seeds.copy()
    for it in range(1, max_iter + 1):
        lost = P[dangling].sum(axis=0, keepdims=True)                   # mass sitting on dangling nodes
        new = damping * (T @ P) + (damping * lost + (1.0 - damping)) * seeds
        delta = np.abs(new - P).sum(axis=0).max()
        P = new
        if delta < tol:
            return P, it, float(delta)
    raise RuntimeError(f"PPR did not converge in {max_iter} iterations (last change {delta:.3e})")


def wine_ppr_matrix(graph, damping, tol=TOL):
    """W[j, i] = PPR mass on wine i when the only seed is wine j. Also returns solver info."""
    T, dangling = graph.transition()
    seeds = np.zeros((len(graph.nodes), graph.n_wines))
    seeds[np.arange(graph.n_wines), np.arange(graph.n_wines)] = 1.0
    P, it, delta = ppr(T, dangling, seeds, damping, tol)
    return P[: graph.n_wines].T.copy(), {"iterations": it, "last_l1_change": delta,
                                         "column_sum_min": float(P.sum(axis=0).min()),
                                         "column_sum_max": float(P.sum(axis=0).max())}


def kg_scores(W, hist_rows, cand_rows):
    """PPR with uniform seeds on the liked wines = mean of their single-seed rows."""
    return W[np.ix_(hist_rows, cand_rows)].mean(axis=0)


def explain(graph, history, candidate, max_paths=5):
    """Paths that really exist in the graph between liked wines and a candidate.

    Returns [(liked WineID, [node, node, ...])], shortest first: wine - attribute - wine,
    then wine - attribute - attribute - wine (hierarchy), never invented.
    """
    A, idx = graph.A, graph.index
    c = idx[wine_node(candidate)]
    c_nb = set(A[c].indices)
    out = []
    for h in history:
        s = idx[wine_node(h)]
        s_nb = set(A[s].indices)
        for a in sorted(s_nb & c_nb):
            out.append((int(h), [graph.nodes[s], graph.nodes[a], graph.nodes[c]]))
        for a in sorted(s_nb - c_nb):
            if a < graph.n_wines:
                continue
            for b in sorted(set(A[a].indices) & c_nb):
                if b >= graph.n_wines:
                    out.append((int(h), [graph.nodes[s], graph.nodes[a], graph.nodes[b], graph.nodes[c]]))
    out.sort(key=lambda p: (len(p[1]), p[0], p[1]))
    return out[:max_paths]


def relation_of(graph, a, b):
    """Relation label of the edge between two nodes (for printing an explanation)."""
    t = graph.triples
    m = t[((t["head"] == a) & (t["tail"] == b)) | ((t["head"] == b) & (t["tail"] == a))]
    return m["relation"].iloc[0] if len(m) else None


KG_FILE = ROOT / "EDA" / "processed" / "kg_triples.tsv"
