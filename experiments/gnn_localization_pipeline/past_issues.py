"""Past-issue graph: localization as issue -> function link prediction, recommender-style.

For issue i (time t), candidate neighbours are past issues j whose fix landed before t (fix time = earliest end
time of j's gold nodes). Similarity s_ij = cosine of mean query embeddings (GREPO's released ones). The k most
similar past issues vote for the functions their fixes changed, mapped to the version alive at t through the
version chain (lineage):   cf(v) = sum_j max(s_ij, 0) * [lineage(v) in fix(j)]

--build BASE writes <repo>_<BASE>_past.pt = BASE graphs + a heterogeneous layer:
  past-issue nodes (the top-k similar past issues that fixed something in the pool), edge types
  8 = past issue -> function it fixed, 9 = reverse; 4 new columns
  [is_past_issue, similarity (issue nodes), cf score / max (function nodes), log1p(#voting issues) / 2].
usage: python past_issues.py --repos csvkit streamlink dvc pylint --build ppr pprcf
"""
import argparse

import numpy as np
import torch

import data


class PastIssues:
    def __init__(self, repo, k=20):
        self.k = k
        g, _, _, _ = data.load_repo(repo)
        ty, en = g.type.flatten().long(), g.endtimestamp.flatten()
        self.lin = data.lineage(repo)
        raw = data.query_embeddings(repo)
        self.ids, self.time, self.fix_time, self.fix_lins, embs = [], [], [], [], []
        for r in data.issue_table(repo).itertuples():
            gold = torch.tensor(r.gold)
            gold = gold[torch.isin(ty[gold], data.CANDIDATE_TYPES)]
            if r.issue_id not in raw or not gold.numel():
                continue
            q = torch.nn.functional.normalize(raw[r.issue_id].float(), dim=1).mean(0)
            embs.append(torch.nn.functional.normalize(q, dim=0))
            self.ids.append(r.issue_id)
            self.time.append(r.time)
            self.fix_time.append(int(en[gold].min()))
            self.fix_lins.append(set(self.lin[gold].tolist()))
        self.E = torch.stack(embs)
        self.row = {i: n for n, i in enumerate(self.ids)}
        self.fix_time = np.array(self.fix_time)

    def neighbours(self, issue_id):
        """Top-k most similar past issues fixed before this issue's time: [(row, sim)]."""
        n = self.row.get(issue_id)
        if n is None:
            return []
        past = np.flatnonzero(self.fix_time < self.time[n])
        if not len(past):
            return []
        s = (self.E[past] @ self.E[n]).numpy()
        top = np.argsort(-s)[:self.k]
        return [(int(past[j]), float(s[j])) for j in top]

    def cf(self, issue_id):
        """{lineage: (score, #voters)} from the top-k neighbours."""
        out = {}
        for j, s in self.neighbours(issue_id):
            for L in self.fix_lins[j]:
                sc, c = out.get(L, (0.0, 0))
                out[L] = (sc + max(s, 0.0), c + 1)
        return out


def add_layer(g, P):
    """Append past-issue nodes and typed edges to one issue graph."""
    ids = g.original_node_id
    by_lin = {}
    for i, (L, c) in enumerate(zip(P.lin[ids].tolist(), g.candidate_mask.tolist())):
        if c:
            by_lin.setdefault(L, []).append(i)
    cf = P.cf(g.issue_id)
    n = g.num_nodes
    feat = torch.zeros(n, 4)
    best = max([s for s, _ in cf.values()], default=0.0) or 1.0
    for L, idx in by_lin.items():
        if L in cf:
            s, c = cf[L]
            feat[idx, 2] = s / best
            feat[idx, 3] = float(np.log1p(c) / 2)
    sims, src, dst = [], [], []
    for j, s in P.neighbours(g.issue_id):
        targets = [i for L in P.fix_lins[j] for i in by_lin.get(L, [])]
        if targets:
            sims.append(s)
            src += [n + len(sims) - 1] * len(targets)
            dst += targets
    m = len(sims)
    x_old = torch.cat([g.x, feat], 1)
    x_issue = torch.zeros(m, x_old.shape[1])
    if m:
        x_issue[:, -4] = 1
        x_issue[:, -3] = torch.tensor(sims)
    g.x = torch.cat([x_old, x_issue], 0)
    e = torch.tensor([src, dst], dtype=torch.long) if src else torch.empty((2, 0), dtype=torch.long)
    g.edge_index = torch.cat([g.edge_index, e, e.flip(0)], 1)
    g.edge_type = torch.cat([g.edge_type, torch.full((e.shape[1],), 8), torch.full((e.shape[1],), 9)])
    g.y = torch.cat([g.y, torch.zeros(m)])
    g.candidate_mask = torch.cat([g.candidate_mask, torch.zeros(m, dtype=torch.bool)])
    g.original_node_id = torch.cat([ids, -1 - torch.arange(m)])  # issue node k has id -(k+1)
    return g, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--build", nargs="+", default=["ppr", "pprcf"])
    args = ap.parse_args()
    for repo in args.repos:
        P = PastIssues(repo, args.k)
        for base in args.build:
            graphs = data.load_graphs(repo, base)
            added = [add_layer(g, P)[1] for gs in graphs.values() for g in gs]
            data.save_graphs(graphs, repo, f"{base}_past")
            print(f"{repo}: wrote {base}_past, past-issue nodes per graph median {np.median(added):.0f}", flush=True)


if __name__ == "__main__":
    main()
