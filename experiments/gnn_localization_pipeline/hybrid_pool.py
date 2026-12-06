"""Hybrid candidate pools: 1-hop anchor neighbourhood  U  BM25 top-N (plus their class / file containers).

Adds 3 node features (columns 12-14) from bm25.py's saved top-1000 per issue:
  12 BM25 score / best BM25 score of the issue     13 1 - log1p(rank) / log1p(1000)     14 in the added top-N
(0 outside the top-1000).
  default                     -> <repo>_hybrid.pt
  --n 0 --variant hybrid_feat -> ablation: 1-hop pool + BM25 features (no added nodes)
  --no-features --variant hybrid_nodes -> ablation: hybrid pool, BM25 features zeroed
usage: python hybrid_pool.py --repos csvkit streamlink dvc pylint
"""
import argparse
import math
import time

import torch

import data


def bm25_features(g, ids, scores, n_top):
    pos = {v: i for i, v in enumerate(g.original_node_id.tolist())}
    f = torch.zeros(g.num_nodes, 3)
    best = float(scores[0]) if len(scores) and float(scores[0]) > 0 else 1.0
    for rank, (v, sc) in enumerate(zip(ids.tolist(), scores.float().tolist()), start=1):
        i = pos.get(v)
        if i is not None and math.isfinite(sc):
            f[i, 0] = max(sc, 0) / best
            f[i, 1] = 1 - math.log1p(rank) / math.log1p(1000)
            f[i, 2] = float(rank <= n_top)
    return f


def bm25_top(repo):
    return torch.load(data.PREPARED / f"{repo}_bm25_top.pt", weights_only=False)


def no_hits():
    return torch.empty(0, dtype=torch.long), torch.empty(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--variant", default="hybrid")
    ap.add_argument("--no-features", action="store_true")
    args = ap.parse_args()
    for repo in args.repos:
        t0 = time.time()
        top = bm25_top(repo)
        graphs = {}
        for s, recs in data.split_records(repo).items():
            graphs[s] = []
            for r in recs:
                ids, scores = top.get(r["issue_id"], no_hits())
                g = data.make_issue_graph(r, hops=1, extra=ids[:args.n].tolist())
                f = bm25_features(g, ids, scores, args.n)
                g.x = torch.cat([g.x, torch.zeros_like(f) if args.no_features else f], dim=1)
                graphs[s].append(g)
        data.save_graphs(graphs, repo, args.variant)
        print(f"{repo}: {args.variant} (1-hop + BM25 top-{args.n}), test coverage {data.coverage(graphs['test']):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
