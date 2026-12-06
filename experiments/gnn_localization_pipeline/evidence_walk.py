"""Pixie-style random walk over the past-issue / function bipartite graph (CS224W recommender-systems lecture).

Built only from issues fixed BEFORE the current issue's time:
  issue j --evidence--> lineage   (j's GREPO anchors, extractor + inferer, + j's BM25 top-20)
  issue j --fixed-----> lineage   (j's gold class/function nodes)
The walk goes  i's evidence -> past issues sharing that evidence -> what they fixed:
  sim_ev(i, j) = |E_i & E_j| / sqrt(|E_i| |E_j|)
  walk(v)      = sum over the top-k past issues by sim_ev of sim_ev(i, j) * [lineage(v) in F_j]
Unlike past_issues.cf (which picks past issues by text-embedding similarity) this uses no text at all.

--base BASE (a graph set with a past-issue layer) writes <repo>_<BASE>_walk.pt: walk issue nodes, edge types
10 = walk issue -> function it fixed, 11 = reverse, and 2 columns
  function nodes: [walk score / max, log1p(#voting issues) / 2];  walk issue nodes: [evidence sim, 1].
--diagnose prints the in-pool AUC of walk vs cf (gold vs non-gold candidates) on test issues.
usage: python evidence_walk.py --repos csvkit streamlink dvc pylint --base pprcf_past
"""
import argparse

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import rankdata

import data
from hybrid_pool import bm25_top
from past_issues import PastIssues

BM25_SEEDS = 20


class EvidenceWalk:
    def __init__(self, repo, P: PastIssues, k=20):
        self.P, self.k = P, k
        n_lin, n_nodes = int(P.lin.max()) + 1, P.lin.numel()
        top = bm25_top(repo)
        recs = {r["issue_id"]: r for r in data.issue_table(repo).to_dict("records")}
        rows, cols = [], []
        for n, iid in enumerate(P.ids):
            r = recs[iid]
            nodes = {int(v) for v in r["ext"]} | {int(v) for lst in r["inf_lists"] for v in lst}
            nodes |= set(top.get(iid, (torch.empty(0, dtype=torch.long), None))[0][:BM25_SEEDS].tolist())
            lins = {int(P.lin[v]) for v in nodes if 0 <= v < n_nodes}
            rows += [n] * len(lins)
            cols += sorted(lins)
        E = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(P.ids), n_lin))
        self.E = sp.diags(1 / np.sqrt(np.asarray(E.sum(1)).ravel()).clip(min=1)) @ E

    def neighbours(self, issue_id):
        n = self.P.row.get(issue_id)
        if n is None:
            return []
        past = np.flatnonzero(self.P.fix_time < self.P.time[n])
        if not len(past):
            return []
        s = (self.E[past] @ self.E[n].T).toarray().ravel()
        top = np.argsort(-s)[:self.k]
        return [(int(past[j]), float(s[j])) for j in top if s[j] > 0]

    def walk(self, issue_id):
        """{lineage: (score, #voters)}, same format as PastIssues.cf."""
        out = {}
        for j, s in self.neighbours(issue_id):
            for L in self.P.fix_lins[j]:
                sc, c = out.get(L, (0.0, 0))
                out[L] = (sc + s, c + 1)
        return out


def add_walk_layer(g, W):
    P = W.P
    n, ids = g.num_nodes, g.original_node_id
    by_lin = {}
    for i, (v, c) in enumerate(zip(ids.tolist(), g.candidate_mask.tolist())):
        if c and v >= 0:
            by_lin.setdefault(int(P.lin[v]), []).append(i)
    wk = W.walk(g.issue_id)
    best = max([s for s, _ in wk.values()], default=0.0) or 1.0
    new = torch.zeros(n, 2)
    for L, idx in by_lin.items():
        if L in wk:
            s, c = wk[L]
            new[idx, 0], new[idx, 1] = s / best, float(np.log1p(c) / 2)
    sims, src, dst = [], [], []
    for j, s in W.neighbours(g.issue_id):
        targets = [i for L in P.fix_lins[j] for i in by_lin.get(L, [])]
        if targets:
            sims.append(s)
            src += [n + len(sims) - 1] * len(targets)
            dst += targets
    m = len(sims)
    x_issue = torch.zeros(m, g.x.shape[1] + 2)
    if m:
        x_issue[:, g.x.shape[1] - 4] = 1  # is_past_issue: first of the 4 columns past_issues.add_layer appended
        x_issue[:, -2] = torch.tensor(sims)
        x_issue[:, -1] = 1
    g.x = torch.cat([torch.cat([g.x, new], 1), x_issue], 0)
    e = torch.tensor([src, dst], dtype=torch.long) if src else torch.empty((2, 0), dtype=torch.long)
    g.edge_index = torch.cat([g.edge_index, e, e.flip(0)], 1)
    g.edge_type = torch.cat([g.edge_type, torch.full((e.shape[1],), 10), torch.full((e.shape[1],), 11)])
    g.y = torch.cat([g.y, torch.zeros(m)])
    g.candidate_mask = torch.cat([g.candidate_mask, torch.zeros(m, dtype=torch.bool)])
    g.original_node_id = torch.cat([ids, ids.min().clamp(max=0) - 1 - torch.arange(m)])  # continue the -(k+1) ids
    return g, m


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def diagnose(repo, P, W, base):
    pos, neg = {"cf": [], "walk": []}, {"cf": [], "walk": []}
    for g in data.load_graphs(repo, base)["test"]:
        c = g.candidate_mask & (g.original_node_id >= 0)
        lins = P.lin[g.original_node_id[c]].tolist()
        y = g.y[c].numpy() > 0
        for name, votes in (("cf", P.cf(g.issue_id)), ("walk", W.walk(g.issue_id))):
            s = np.array([votes.get(L, (0.0, 0))[0] for L in lins])
            pos[name].append(s[y]); neg[name].append(s[~y])
    print(f"{repo}: in-pool AUC (gold vs non-gold), cf {auc(np.concatenate(pos['cf']), np.concatenate(neg['cf'])):.3f}, "
          f"walk {auc(np.concatenate(pos['walk']), np.concatenate(neg['walk'])):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--base", default="pprcf_past")
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()
    for repo in args.repos:
        P = PastIssues(repo, args.k)
        W = EvidenceWalk(repo, P, args.k)
        if args.diagnose:
            diagnose(repo, P, W, args.base)
            continue
        graphs = data.load_graphs(repo, args.base)
        added = [add_walk_layer(g, W)[1] for gs in graphs.values() for g in gs]
        data.save_graphs(graphs, repo, f"{args.base}_walk")
        print(f"{repo}: wrote {args.base}_walk, walk issue nodes per graph median {np.median(added):.0f}", flush=True)


if __name__ == "__main__":
    main()
