"""Second setting: localize the NON-TEST code a fix changes.

18-51% of GREPO gold class/function nodes are tests (streamlink 18%, pylint 39%, dvc 40%, csvkit 51%) (tests the fix PR edits alongside the source). This setting drops them
from the gold set: y and gold_ids keep only non-test gold, and issues whose gold is all tests are removed from
every split. Test functions stay in the pools as ordinary (negative) candidates. Same pools, features, splits.
usage: python nontest_labels.py --variants onehop hybrid pprcf_past_walk pprcf_past_walk_tests pprcf_past_walk_qc
       -> <repo>_<variant>_nt.pt
"""
import argparse

import torch

import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--variants", nargs="+",
                    default=["onehop", "hybrid", "pprcf_past_walk", "pprcf_past_walk_tests", "pprcf_past_walk_qc"])
    args = ap.parse_args()
    for repo in args.repos:
        is_test = torch.from_numpy(data.node_info(repo)[2])
        for v in args.variants:
            graphs, out = data.load_graphs(repo, v), {}
            for split, gs in graphs.items():
                out[split] = []
                for g in gs:
                    ids = g.original_node_id
                    test_node = torch.zeros(g.num_nodes, dtype=torch.bool)
                    test_node[ids >= 0] = is_test[ids[ids >= 0]]
                    gold = g.gold_ids[~is_test[g.gold_ids]]
                    if gold.numel():
                        g.y = g.y * (~test_node).float()
                        g.gold_ids, g.gold_size = gold, int(gold.numel())
                        out[split].append(g)
            data.save_graphs(out, repo, f"{v}_nt")
            print(f"{repo}: wrote {v}_nt, issues kept " + ", ".join(f"{s} {len(out[s])}/{len(graphs[s])}" for s in out) +
                  f"; test coverage {data.coverage(out['test']):.3f}", flush=True)


if __name__ == "__main__":
    main()
