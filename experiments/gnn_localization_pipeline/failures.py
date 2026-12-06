"""Why does all@20 fail?  Splits the large repos' test issues into pool misses (some gold node is not a candidate)
and ranking failures (all gold in the pool, worst gold rank > 20), and describes the gold nodes ranked below 20.

Needs saved scores: python train.py --variant pprcf_past --models gat --seeds 1 --save-scores
usage: python failures.py results/scores/joint_pprcf_past__gat_s0.pt --variant pprcf_past
Feature columns read below follow the pprcf_past layout (12-14 BM25, 15-24 distance labels, 28-31 past-issue layer).
"""
import argparse
import re

import numpy as np
import pandas as pd
import torch

import data


def stem(name):
    return re.sub(r"^(test_?)+|_?test$", "", name.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--variant", default="pprcf_past")
    args = ap.parse_args()
    S = torch.load(args.scores, weights_only=False)["test"]
    rows, n_issues, n_pool_miss = [], 0, 0
    for repo in data.BIG:
        files, names, is_test = data.node_info(repo)
        for g in data.load_graphs(repo, args.variant)["test"]:
            ids, score, gold = S[(repo, g.issue_id)]
            n_issues += 1
            rank = {int(v): r + 1 for r, v in enumerate(ids[np.argsort(-score, kind="stable")])}
            if not all(v in rank for v in gold):
                n_pool_miss += 1
                continue
            x = g.x[g.candidate_mask].numpy()
            row_of = {int(v): i for i, v in enumerate(ids)}
            top_gold = [v for v in gold if rank[v] <= 20]
            for v in gold:
                if rank[v] <= 20:
                    continue
                f = x[row_of[v]]
                src_names = {stem(names[u]) for u in gold if u != v and not is_test[u]}
                rows.append(dict(
                    repo=repo, issue=g.issue_id, rank=rank[v], gold=len(gold), n_missed=sum(rank[u] > 20 for u in gold),
                    is_test=is_test[v], anchor=f[5] + f[6] > 0, bm25_top100=f[14] > 0, cf_vote=f[30] > 0,
                    d_anchor=int(np.argmax(f[15:20])),
                    same_file_as_found_gold=any(files[u] == files[v] for u in top_gold),
                    test_names_a_gold=bool(is_test[v]) and stem(names[v]) in src_names and stem(names[v]) != "",
                ))
    d = pd.DataFrame(rows)
    iss = d.groupby(["repo", "issue"]).agg(n_missed=("n_missed", "first"), gold=("gold", "first"))
    print(f"{n_issues} test issues: pool misses {n_pool_miss} ({n_pool_miss / n_issues:.2f}), "
          f"ranking failures {len(iss)} ({len(iss) / n_issues:.2f}), {len(d)} gold nodes ranked below 20")
    print(f"  ranking failures missing exactly one gold node: {(iss.n_missed == 1).mean():.2f}")
    print(f"  missed node rank 21-50 {(d['rank'] <= 50).mean():.2f}, 51-100 {d['rank'].between(51, 100).mean():.2f}, "
          f">100 {(d['rank'] > 100).mean():.2f}")
    cols = ["is_test", "anchor", "bm25_top100", "cf_vote", "same_file_as_found_gold", "test_names_a_gold"]
    print(pd.concat([d.groupby("repo")[cols].mean(), d[cols].mean().rename("all").to_frame().T]).round(2).to_string())
    print("hops to the nearest anchor (4 = >=4):", d.d_anchor.value_counts(normalize=True).sort_index().round(2).to_dict())
    print(f"missed tests named after a gold source function: {d[d.is_test].test_names_a_gold.mean():.3f}")


if __name__ == "__main__":
    main()
