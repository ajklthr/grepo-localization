"""Inputs for the query-conditioned encoder (models.QCRanker): one embedding table + two index columns per node.

Table rows (fp16, 256 dims): row 0 = zeros (no embedding); then, per repo, the released code-content embedding of
every node that appears in any issue graph, and the issue embedding of every issue (mean of its L2-normalised
rewritten-query embeddings). The 4096-dim GREPO embeddings are L2-normalised and reduced to 256 dims with PCA
fitted ONLY on train-split issues (their pool candidates and their queries): unsupervised, no labels.

Per node, two columns are appended to x (small integers stored as float):
  emb_idx  code node -> its content row;  past-issue / walk issue node -> that PAST issue's query row;  else 0
  q_idx    the current issue's query row (same for every node of the graph)
The past-issue and walk node order is rebuilt exactly as past_issues.add_layer / evidence_walk.add_walk_layer made it.

usage: python query_embeddings.py --base pprcf_past_walk   -> <repo>_<base>_qc.pt and PREPARED/qc_table.pt
Needs the embeddings: python data.py --download --embeddings
"""
import argparse
import time

import numpy as np
import torch
from torch.nn.functional import normalize

import data
from evidence_walk import EvidenceWalk
from past_issues import PastIssues

DIM = 256
CHUNK = 8192
TABLE = "qc_table.pt"


def issue_embeddings(repo):
    """{issue_id: unit vector}: mean of the normalised rewritten-query embeddings."""
    return {i: normalize(normalize(v.float(), dim=1).mean(0), dim=0) for i, v in data.query_embeddings(repo).items()}


def read_nodes(ne, ids):
    """Normalised float32 embeddings for ids (all must exist), read in chunks."""
    parts = []
    for s in range(0, len(ids), CHUNK):
        found, E = ne.get(ids[s:s + CHUNK])
        assert len(found) == len(ids[s:s + CHUNK])
        parts.append(normalize(E, dim=1))
    return torch.cat(parts) if parts else torch.zeros(0, ne.data.shape[1])


def past_nodes(g, P, W):
    """Past-issue rows (P.ids index) of g's issue nodes, in node order: past-issue layer first, then walk layer."""
    pool = {int(P.lin[v]) for v, c in zip(g.original_node_id.tolist(), g.candidate_mask.tolist()) if c and v >= 0}
    rows = []
    for nb in (P.neighbours(g.issue_id), W.neighbours(g.issue_id)):
        rows += [j for j, _ in nb if any(L in pool for L in P.fix_lins[j])]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    ap.add_argument("--base", default="pprcf_past_walk")
    args = ap.parse_args()
    t0 = time.time()
    graphs = {r: data.load_graphs(r, args.base) for r in args.repos}
    iemb = {r: issue_embeddings(r) for r in args.repos}

    # 1. PCA on train-split material only
    rng = np.random.default_rng(0)
    sample = []
    for r in args.repos:
        cand = torch.cat([g.original_node_id[g.candidate_mask] for g in graphs[r]["train"]]).unique().numpy()
        pick = rng.choice(cand, min(len(cand), 15000), replace=False)
        sample.append(read_nodes(data.NodeEmbeddings(r), sorted(pick.tolist())))
        sample.append(torch.stack([iemb[r][g.issue_id] for g in graphs[r]["train"] if g.issue_id in iemb[r]]))
    X = torch.cat(sample)
    mu = X.mean(0)
    _, S, V = torch.pca_lowrank(X - mu, q=DIM, center=False, niter=4)
    kept = float((S ** 2).sum() / ((X - mu) ** 2).sum())
    print(f"PCA on {len(X)} train vectors: {DIM} dims keep {kept:.3f} of the variance ({time.time() - t0:.0f}s)", flush=True)
    proj = lambda E: ((E - mu) @ V).half()

    # 2. table rows, 3. index columns
    table, offset = [torch.zeros(1, DIM, dtype=torch.float16)], 1
    for r in args.repos:
        ne = data.NodeEmbeddings(r)
        ids = torch.cat([g.original_node_id for gs in graphs[r].values() for g in gs]).unique().tolist()
        ids = [v for v in ids if v >= 0 and v in ne.row_of]
        node_row = {v: offset + i for i, v in enumerate(ids)}
        table.append(proj(read_nodes(ne, ids)))
        offset += len(ids)
        iss = sorted(iemb[r])
        issue_row = {iid: offset + i for i, iid in enumerate(iss)}
        table.append(proj(torch.stack([iemb[r][i] for i in iss])))
        offset += len(iss)
        P = PastIssues(r, 20)
        W = EvidenceWalk(r, P, 20)
        for gs in graphs[r].values():
            for g in gs:
                oid = g.original_node_id.tolist()
                emb = [node_row.get(v, 0) if v >= 0 else 0 for v in oid]
                rows = past_nodes(g, P, W)
                neg = [i for i, v in enumerate(oid) if v < 0]
                assert len(rows) == len(neg), (r, g.issue_id, len(rows), len(neg))
                for i in neg:
                    emb[i] = issue_row.get(P.ids[rows[-1 - oid[i]]], 0)  # node id -(k+1) is the k-th issue node
                q = issue_row.get(g.issue_id, 0)
                g.x = torch.cat([g.x, torch.tensor(emb, dtype=torch.float32)[:, None],
                                 torch.full((g.num_nodes, 1), float(q))], 1)
        data.save_graphs(graphs[r], r, f"{args.base}_qc")
        print(f"{r}: {len(ids)} node rows, {len(iss)} issue rows, wrote {args.base}_qc ({time.time() - t0:.0f}s)", flush=True)
    T = torch.cat(table)
    torch.save(T, data.PREPARED / TABLE)
    print(f"table {tuple(T.shape)}, {T.numel() * 2 / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
