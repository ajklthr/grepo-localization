"""Heterogeneous "tests" relation: link each test function/class to the source file it tests, by the naming
convention test_X.py / X_test.py <-> X.py (only files already in the issue graph). Edge types 12 (test node ->
source file) and 13 (reverse), plus one column has_mirror (test candidates).

Why: about 39% of the gold nodes that miss the top 20 are tests; without this edge, "the source function is
likely gold" is 3+ hops away from the test.
usage: python test_links.py --repos csvkit streamlink dvc pylint --base pprcf_past_walk
"""
import argparse
import re

import numpy as np
import torch

import data


def file_stem(f):
    return re.sub(r"^test_|_test$", "", f.rsplit("/", 1)[-1].removesuffix(".py"))


def add_test_edges(g, files, is_test):
    ids = g.original_node_id
    real = ids >= 0
    src = {}
    for i in (real & (g.x[:, 2] > 0)).nonzero().flatten().tolist():  # python file nodes
        v = int(ids[i])
        if not is_test[v]:
            src.setdefault(file_stem(files[v]), []).append(i)
    s, d = [], []
    has = torch.zeros(g.num_nodes, 1)
    for i in (g.candidate_mask & real).nonzero().flatten().tolist():
        v = int(ids[i])
        if is_test[v]:
            for j in src.get(file_stem(files[v]), []):
                s.append(i); d.append(j)
                has[i, 0] = 1
    e = torch.tensor([s, d], dtype=torch.long) if s else torch.empty((2, 0), dtype=torch.long)
    g.edge_index = torch.cat([g.edge_index, e, e.flip(0)], 1)
    g.edge_type = torch.cat([g.edge_type, torch.full((e.shape[1],), 12), torch.full((e.shape[1],), 13)])
    g.x = torch.cat([g.x, has], 1)
    return g, len(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--base", default="pprcf_past_walk")
    args = ap.parse_args()
    for repo in args.repos:
        files, _, is_test = data.node_info(repo)
        graphs = data.load_graphs(repo, args.base)
        n = [add_test_edges(g, files, is_test)[1] for gs in graphs.values() for g in gs]
        data.save_graphs(graphs, repo, f"{args.base}_tests")
        print(f"{repo}: wrote {args.base}_tests, test->source edges per graph median {np.median(n):.0f}", flush=True)


if __name__ == "__main__":
    main()
