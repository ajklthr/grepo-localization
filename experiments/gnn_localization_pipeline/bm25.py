"""BM25 keyword retrieval over every class/function alive at issue time (the strong non-graph baseline, and the
source of the hybrid pool's extra candidates).

Document = file path + qualified name + code. Query = GREPO's rewritten queries + keywords + mentioned code
entities (available at issue time; GREPO's issue ids do not map to raw GitHub issue text). Identifiers are kept
whole and also split into snake_case / camelCase sub-tokens. Document frequencies are computed over the nodes
alive at issue time only, so no future code leaks into IDF. k1 = 1.2, b = 0.75.

Writes  data/prepared/<repo>_bm25_top.pt   {issue_id: (top-1000 node ids, fp16 scores)}
        results/bm25/<repo>.csv            per issue: rank of the worst gold node (all gold / non-test gold)
usage: python bm25.py --repos csvkit streamlink dvc pylint
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer

import data

TOP = 1000
K1, B = 1.2, 0.75
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
STOP = set("""the a an and or of to in on for is are was were be been it this that with as at by from not no but if
then else elif def class self return import none true false pass raise try except finally while lambda yield
i we you he she they my our your me us can could should would will do does did have has had so""".split())


def tokens(text):
    out = []
    for w in IDENT.findall(text or ""):
        parts = [p.lower() for piece in w.split("_") for p in CAMEL.findall(piece)]
        for t in [w.lower()] + (parts if len(parts) > 1 else []):
            if len(t) > 1 and t not in STOP:
                out.append(t)
    return out


def run(repo):
    t0 = time.time()
    g, _, rewr, _ = data.load_repo(repo)
    ty = g.type.flatten().long()
    st, en = g.starttimestamp.flatten(), g.endtimestamp.flatten()
    nodes = data.node_table(repo)
    assert nodes.num_rows == ty.numel()
    cand = torch.isin(ty, data.CANDIDATE_TYPES).nonzero().flatten()
    paths, names, attrs = (nodes.column(c).to_pylist() for c in ("path", "name", "attr"))
    docs = []
    for v in cand.tolist():
        try:
            code = json.loads(attrs[v]).get("code", "")
        except (json.JSONDecodeError, TypeError):
            code = ""
        docs.append(f"{paths[v]} {names[v]} {code}")
    vec = CountVectorizer(analyzer=tokens, dtype=np.float32)
    tf = vec.fit_transform(docs).tocsr()
    dl = np.asarray(tf.sum(1)).ravel()
    norm = K1 * (1 - B + B * dl / dl.mean())
    W = tf.copy()
    W.data = W.data * (K1 + 1) / (W.data + np.repeat(norm, np.diff(W.indptr)))
    W = W.tocsc()
    binary = (tf > 0).astype(np.float32).tocsc()
    vocab = vec.vocabulary_
    is_test = data.node_info(repo)[2]

    split = data.chronological_split(data.issue_table(repo))
    cst, cen = st[cand].numpy(), en[cand].numpy()
    pos_of = {v: k for k, v in enumerate(cand.tolist())}
    rows, tops = [], {}
    for r in split.itertuples():
        rw = rewr.get(str(r.issue_id), {}) or {}
        q = " ".join(" ".join(rw.get(k) or []) for k in ("query", "keyword", "code_entity"))
        alive = (cst <= r.time) & (r.time < cen)
        n_alive = int(alive.sum())
        score = np.full(len(cand), -np.inf)
        qt = [vocab[t] for t in tokens(q) if t in vocab]
        if qt:
            cols, cnt = np.unique(qt, return_counts=True)
            df = np.asarray(binary[:, cols].T @ alive.astype(np.float32)).ravel()
            idf = np.log(1 + (n_alive - df + 0.5) / (df + 0.5))
            score = np.where(alive, np.asarray(W[:, cols] @ (idf * cnt)).ravel(), -np.inf)
        rank = {}
        for v in r.gold:
            p = pos_of.get(v)
            rank[v] = int((score > score[p]).sum()) + 1 if p is not None and alive[p] and np.isfinite(score[p]) else np.inf
        order = np.argsort(-score)[:min(TOP, n_alive)]
        tops[r.issue_id] = (cand[order], torch.from_numpy(score[order]).half())
        nontest = [rank[v] for v in r.gold if not is_test[v]]
        rows.append(dict(issue_id=r.issue_id, split=r.split, gold=len(r.gold), worst_rank=max(rank.values()),
                         worst_rank_nontest=max(nontest) if nontest else np.nan))
    data.PREPARED.mkdir(parents=True, exist_ok=True)
    torch.save(tops, data.PREPARED / f"{repo}_bm25_top.pt")
    out = data.RESULTS / "bm25"
    out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / f"{repo}.csv", index=False)
    t = d[d.split == "test"]
    print(f"{repo}: {len(docs)} class/function docs, vocab {len(vocab)}; BM25 alone on test: all@20 "
          f"{(t.worst_rank <= 20).mean():.3f}, all@50 {(t.worst_rank <= 50).mean():.3f} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=data.REPOS)
    for repo in ap.parse_args().repos:
        run(repo)


if __name__ == "__main__":
    main()
