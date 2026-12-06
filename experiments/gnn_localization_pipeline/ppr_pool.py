"""Graph-propagated evidence on the WHOLE code graph alive at issue time.

Personalized PageRank (PPR) from the issue's evidence nodes, 3 channels:
  anchor  seeds = GREPO anchors (extractor weight 1, + inferer votes)
  bm25    seeds = BM25 top-20 (weight ~ BM25 score)
  all     the two mixed 50/50  (with --cf: anchors, BM25 and past-fix votes, 1/3 each)
Distance labels (labeling trick): hops to the nearest anchor and to the nearest BM25 seed, one-hot {0,1,2,3,>=4}.

The PPR teleport alpha is picked on VAL issues (complete coverage of a pool of the hybrid pool's size).
Writes (feature columns: 0-11 base, 12-14 BM25, then)
  <repo>_dist.pt      hybrid pool + distance labels (15-24)                       [ablation]
  <repo>_distppr.pt   hybrid pool + distance labels + PPR features (25-27)        [ablation]
  <repo>_ppr.pt       PPR pool: anchors + top-N class/function nodes by PPR(all), N = that issue's hybrid pool
                      size, + their containers; same 28 features
  --cf: <repo>_pprcf.pt   PPR pool where PPR(all) is also seeded by past fixes (past_issues.PastIssues)
PPR feature = log10(pi * n_alive) clipped to [-4, 4] / 4 (0 = the uniform level).
usage: python ppr_pool.py --repos csvkit streamlink dvc pylint [--cf]
"""
import argparse
import time

import numpy as np
import scipy.sparse as sp
import torch

import data
from hybrid_pool import bm25_features, bm25_top, no_hits

ALPHAS = (0.1, 0.25, 0.5)
MAXD = 4
BM25_SEEDS = 20
ITERS = 30


class AliveGraph:
    """Undirected code graph with each edge's alive interval, sliced to the graph alive at time t."""

    def __init__(self, repo):
        g, _, _, _ = data.load_repo(repo)
        self.n = g.type.numel()
        ty = g.type.flatten().long().numpy()
        self.st, self.en = g.starttimestamp.flatten().numpy(), g.endtimestamp.flatten().numpy()
        src, dst = g.edge_index.long()
        lo, hi = torch.minimum(src, dst), torch.maximum(src, dst)
        key = torch.unique(lo * self.n + hi).numpy()
        self.a, self.b = key // self.n, key % self.n
        self.est = np.maximum(self.st[self.a], self.st[self.b])
        self.een = np.minimum(self.en[self.a], self.en[self.b])
        self.is_cand = np.isin(ty, [3, 4])

    def at(self, t):
        m = (self.est <= t) & (t < self.een)
        a, b = self.a[m], self.b[m]
        A = sp.csr_matrix((np.ones(2 * len(a), np.float32), (np.r_[a, b], np.r_[b, a])), shape=(self.n, self.n))
        return A, (self.st <= t) & (t < self.en)


def ppr(A, S, alpha, iters=ITERS):
    deg = np.asarray(A.sum(1)).ravel()
    inv = np.where(deg > 0, 1 / np.maximum(deg, 1), 0).astype(np.float32)[:, None]
    X = S.copy()
    for _ in range(iters):
        X = alpha * S + (1 - alpha) * (A @ (inv * X))
    return X


def distances(A, seeds, n):
    d = np.full(n, MAXD, np.int8)
    if len(seeds) == 0:
        return d
    frontier = np.zeros(n, bool)
    frontier[seeds] = True
    d[seeds] = 0
    seen = frontier.copy()
    for k in range(1, MAXD):
        nxt = ((A @ frontier.astype(np.float32)) > 0) & ~seen
        d[nxt] = k
        seen |= nxt
        frontier = nxt
    return d


def seed_matrix(r, alive, top, n, cfw=None):
    """n x 3 personalization: anchor, bm25, all (past-fix votes cfw mixed into 'all' if given)."""
    S = np.zeros((n, 3), np.float32)
    for v in r["ext"]:
        if 0 <= v < n and alive[v]:
            S[v, 0] += 1
    for lst in r["inf_lists"]:
        for v in set(lst):
            if 0 <= v < n and alive[v]:
                S[v, 0] += 1
    ids, scores = top.get(r["issue_id"], no_hits())
    ids, scores = ids[:BM25_SEEDS].numpy(), np.nan_to_num(scores[:BM25_SEEDS].float().numpy(), neginf=0).clip(min=0)
    S[ids, 1] += scores
    for c in (0, 1):
        if S[:, c].sum() > 0:
            S[:, c] /= S[:, c].sum()
    S[:, 2] = 0.5 * S[:, 0] + 0.5 * S[:, 1]
    if cfw is not None and cfw.sum() > 0:
        S[:, 2] = (S[:, 0] + S[:, 1] + cfw / cfw.sum()) / 3
    if S[:, 2].sum() > 0:
        S[:, 2] /= S[:, 2].sum()
    return S, np.flatnonzero(S[:, 0] > 0), ids


def ppr_pool_ids(pi_all, alive, is_cand, n_keep):
    score = np.where(alive & is_cand, pi_all, -1.0)
    k = min(n_keep, int((alive & is_cand).sum()))
    return np.argpartition(-score, k - 1)[:k] if k > 0 else np.array([], dtype=np.int64)


def graph_features(g, d_anchor, d_bm25, PI, n_alive):
    ids = g.original_node_id.numpy()
    oh = lambda d: torch.nn.functional.one_hot(torch.from_numpy(d[ids].astype(np.int64)), MAXD + 1).float()
    p = torch.from_numpy(np.clip(np.log10(PI[ids] * n_alive + 1e-12), -4, 4) / 4).float()
    return torch.cat([oh(d_anchor), oh(d_bm25)], 1), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--cf", action="store_true", help="also seed PPR with past-fix votes; writes only <repo>_pprcf.pt")
    args = ap.parse_args()
    for repo in args.repos:
        t0 = time.time()
        G = AliveGraph(repo)
        top = bm25_top(repo)
        hyb = data.load_graphs(repo, "hybrid")
        recs = {r["issue_id"]: r for recs in data.split_records(repo).values() for r in recs}
        P = None
        if args.cf:
            from past_issues import PastIssues
            P = PastIssues(repo)
            lin = P.lin.numpy()

        def cf_weights(r, alive):
            if P is None:
                return None
            cf = P.cf(r["issue_id"])
            w = np.zeros(G.n, np.float32)
            idx = np.flatnonzero(alive & G.is_cand)
            w[idx] = [cf.get(L, (0.0, 0))[0] for L in lin[idx].tolist()]
            return w

        # phase 1: alpha on val (pool of the same size as the hybrid pool)
        cov = {a: [] for a in ALPHAS}
        for h in hyb["val"]:
            r = recs[h.issue_id]
            A, alive = G.at(r["time"])
            S, _, _ = seed_matrix(r, alive, top, G.n, cf_weights(r, alive))
            gold, n_keep = set(r["gold"]), int(h.candidate_mask.sum())
            for a in ALPHAS:
                pool = set(ppr_pool_ids(ppr(A, S[:, 2:3], a)[:, 0], alive, G.is_cand, n_keep).tolist())
                cov[a].append(gold <= pool | set(np.flatnonzero(S[:, 0] > 0).tolist()))
        best = max(ALPHAS, key=lambda a: np.mean(cov[a]))
        print(f"{repo}: val coverage of a hybrid-sized PPR pool " +
              ", ".join(f"alpha={a}: {np.mean(cov[a]):.3f}" for a in ALPHAS) + f" -> alpha={best}", flush=True)

        # phase 2: features and pools for every issue
        kinds = ("pprcf",) if args.cf else ("dist", "distppr", "ppr")
        out = {k: {s: [] for s in hyb} for k in kinds}
        for s, gs in hyb.items():
            for h in gs:
                r = recs[h.issue_id]
                A, alive = G.at(r["time"])
                S, anchors, bm25_seeds = seed_matrix(r, alive, top, G.n, cf_weights(r, alive))
                PI = ppr(A, S, best)
                d_anchor, d_bm25 = distances(A, anchors, G.n), distances(A, bm25_seeds, G.n)
                n_alive = int(alive.sum())
                if not args.cf:
                    dist, p = graph_features(h, d_anchor, d_bm25, PI, n_alive)
                    hd = h.clone(); hd.x = torch.cat([h.x, dist], 1); out["dist"][s].append(hd)
                    hg = h.clone(); hg.x = torch.cat([h.x, dist, p], 1); out["distppr"][s].append(hg)
                extra = ppr_pool_ids(PI[:, 2], alive, G.is_cand, int(h.candidate_mask.sum()))
                gp = data.make_issue_graph(r, hops=0, extra=extra.tolist())
                ids, scores = top.get(r["issue_id"], no_hits())
                dist, p = graph_features(gp, d_anchor, d_bm25, PI, n_alive)
                gp.x = torch.cat([gp.x, bm25_features(gp, ids, scores, 100), dist, p], 1)
                out[kinds[-1]][s].append(gp)
        for k, graphs in out.items():
            data.save_graphs(graphs, repo, k)
        print(f"  wrote {', '.join(kinds)}; test coverage {kinds[-1]} {data.coverage(out[kinds[-1]]['test']):.3f} "
              f"vs hybrid {data.coverage(hyb['test']):.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
