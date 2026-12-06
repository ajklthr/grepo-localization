"""Train rankers on one graph variant and write per-issue results for the val and test splits.

Joint (default): ONE model trained on the train issues of all repos, early-stopped on all repos' val issues, and
tested on each repo's test issues. Features are repo-independent (normalised scores, one-hots), so pooling the
training sets is leak-free; each repo keeps its own chronological split. --per-repo trains one model per repo.

usage: python train.py --variant pprcf_past_walk_tests --models gat appnp rgcn --seeds 3
       [--per-repo] [--loss bce|bce+list] [--hidden 64] [--tag NAME] [--save-scores]
Output: results/runs/<tag>__<model>.csv with columns
        repo, split (val/test), issue_id, seed, gold, worst_rank, worst_rank_nontest
        (default tag: joint_<variant> or perrepo_<variant>, + _list for the listwise loss, + _h<hidden> if not 64)
        --save-scores: results/scores/<tag>__<model>_s<seed>.pt  {split: {(repo, issue_id): (ids, scores, gold)}}
"""
import argparse
import time

import pandas as pd
import torch

import data
from models import result_rows, score, train_model


def load(variant, repos):
    graphs = {r: data.load_graphs(r, variant) for r in repos}
    dims = {r: g["train"][0].num_node_features for r, g in graphs.items()}
    assert len(set(dims.values())) == 1, dims
    data.NUM_RELATIONS = max(8, 1 + max(int(g.edge_type.max()) for G in graphs.values() for gs in G.values()
                                        for g in gs if g.edge_type.numel()))
    return graphs


def default_tag(args):
    tag = f"{'perrepo' if args.per_repo else 'joint'}_{args.variant}"
    if args.loss == "bce+list":
        tag += "_list"
    if args.hidden != 64:
        tag += f"_h{args.hidden}"
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--models", nargs="+", default=["gat"])
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--per-repo", action="store_true")
    ap.add_argument("--loss", default="bce", choices=["bce", "bce+list"])
    ap.add_argument("--tag")
    ap.add_argument("--save-scores", action="store_true", help="keep candidate scores (for analysis/failures.py)")
    args = ap.parse_args()
    tag = args.tag or default_tag(args)
    graphs = load(args.variant, args.repos)
    is_test = {r: data.node_info(r)[2] for r in args.repos}
    out_dir = data.RESULTS / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind in args.models:
        t0, rows = time.time(), []
        for s in range(args.seeds):
            fit = lambda repos: train_model(kind, [g for r in repos for g in graphs[r]["train"]],
                                            [g for r in repos for g in graphs[r]["val"]], seed=s,
                                            hidden=args.hidden, layers=args.layers, loss=args.loss)
            joint = None if args.per_repo else fit(args.repos)
            kept = {"val": {}, "test": {}}
            for r in args.repos:
                model = fit([r]) if args.per_repo else joint
                for split in ("val", "test"):
                    scored = score(model, graphs[r][split])
                    rows.append(result_rows(scored, r, split, s, is_test[r]))
                    kept[split].update({(r, g.issue_id): (ids, sc, g.gold_ids.tolist()) for g, ids, sc in scored})
            if args.save_scores:
                (data.RESULTS / "scores").mkdir(parents=True, exist_ok=True)
                torch.save(kept, data.RESULTS / "scores" / f"{tag}__{kind}_s{s}.pt")
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(out_dir / f"{tag}__{kind}.csv", index=False)
        test = df[df.split == "test"]
        summary = " | ".join(f"{r} all@20 {(d.worst_rank <= 20).mean():.3f} all@50 {(d.worst_rank <= 50).mean():.3f}"
                             for r, d in test.groupby("repo", sort=False))
        print(f"{tag} / {kind} ({time.time() - t0:.0f}s): {summary}", flush=True)


if __name__ == "__main__":
    main()
