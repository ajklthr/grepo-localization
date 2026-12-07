"""Learned set-aware decoder (the proposal's method) on top of a frozen encoder.

The encoder scores every candidate once. The decoder then builds the answer one node at a time:
    p(v_{t+1} | q, G, S_t, B_t)   over the unselected shortlist nodes, plus a STOP action,
where S_t is the selected set and B_t the remaining budget. Each candidate's logit is
    scale * z_v  +  MLP([static features of v, relations of v to S_t, budget features])
with the MLP's last layer initialised to zero, so an untrained decoder is exactly Top-K.

Features (all available at issue time):
  static     z-scored encoder score, rank, is class, is test
  relations  max and mean over the selected nodes of 7 pairwise features:
             same file, same class, 1 hop and 2 hops apart in the issue graph (code edges),
             co-fixed by a similar past issue (edge types 8/9), co-fixed by a walk issue (10/11),
             cosine of the released code embeddings
  budget     fraction of the budget used, log remaining budget, log |S|
Training: permutation-insensitive. At every step of an on-policy rollout, the target is "any gold node not yet
selected", or STOP once all shortlisted gold is selected:  loss = -log sum_{y in targets} p(y).
Budgets are sampled from {5, 10, 20, 50} per issue and rollout. With STOP, decoding stops once p(STOP) > 0.5.

Data protocol: the decoder trains on VALIDATION issues (the frozen encoder never trained on them, so their scores
look like test scores). The number of epochs is picked by 5-fold cross-validation inside the validation issues;
the final decoder is trained on all validation issues and evaluated once on the test issues. Repeated for each
encoder seed; per-issue results are averaged over seeds.

Baselines on the same scores and shortlist:
  topk       the first K by encoder score
  greedy     hand-set decoder: z_v + beta * max relation to S, relation and beta tuned on validation
  threshold  every candidate with z >= tau (adaptive size; tau matched to the decoder's mean size on validation)

usage: python decoder.py --scores joint_pprcf_past_walk_tests__rgcn --variant pprcf_past_walk_tests \
                         --emb-variant pprcf_past_walk_qc --name A
       python decoder.py --scores joint_pprcf_past_walk_qc_nt__qcf-gat --variant pprcf_past_walk_qc_nt --name B
Needs train.py --save-scores for the encoder, and query_embeddings.py's table.
"""
import argparse
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

import data

M = 150                       # shortlist: top-M candidates by encoder score
BUDGETS = (5, 10, 20, 50)
PAIRS = ["same_file", "same_class", "hop1", "hop2", "cofix_past", "cofix_walk", "cosine"]
EPOCHS = (0, 2, 5, 10, 20, 30, 40, 60, 80)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- inputs
def node_keys(repo):
    t = data.node_table(repo)
    files = [p or "" for p in t.column("path").to_pylist()]
    names = [n or "" for n in t.column("name").to_pylist()]
    return files, names, data.node_info(repo)[2]


def edge_matrix(g, types, n):
    m = torch.isin(g.edge_type, torch.tensor(types))
    s, d = g.edge_index[:, m].numpy()
    return sp.csr_matrix((np.ones(len(s), np.float32), (s, d)), shape=(n, n))


def issue_item(g, ids, scores, gold, keys, emb_row, table):
    """Shortlist tensors for one issue. ids/scores: encoder output over all candidates (any order)."""
    files, names, is_test = keys
    order = np.argsort(-scores, kind="stable")[:M]
    sel, s = ids[order], scores[order]
    m = len(sel)
    z = (s - scores.mean()) / (scores.std() + 1e-6)
    pos = {v: i for i, v in enumerate(g.original_node_id.tolist())}
    loc = np.array([pos[int(v)] for v in sel])
    n = g.num_nodes
    is_class = g.x[loc, 3].numpy() > 0
    static = np.stack([z, 1 - np.log1p(np.arange(m)) / np.log1p(M), is_class,
                       [is_test[v] for v in sel]], 1).astype(np.float32)

    P = np.zeros((m, m, len(PAIRS)), np.float32)
    f = np.array([files[v] for v in sel], dtype=object)
    P[..., 0] = f[:, None] == f[None, :]
    cont = np.array([f"{files[v]}|{names[v] if c else names[v].rsplit('.', 1)[0]}" for v, c in zip(sel, is_class)],
                    dtype=object)
    has_cls = np.array([not c.endswith("|") for c in cont])
    P[..., 1] = (cont[:, None] == cont[None, :]) & has_cls[:, None]
    A = edge_matrix(g, list(range(8)), n)
    A = ((A + A.T) > 0).astype(np.float32)
    h1 = A[loc][:, loc].toarray() > 0
    h2 = (A @ A[:, loc])[loc].toarray() > 0
    P[..., 2] = h1
    P[..., 3] = h2 & ~h1
    for k, t in ((4, 8), (5, 10)):
        Bm = edge_matrix(g, [t], n)[:, loc]
        P[..., k] = np.log1p((Bm.T @ Bm).toarray()) / 2
    rows = np.array([emb_row.get(int(v), 0) for v in sel])
    E = F.normalize(table[torch.from_numpy(rows)].float(), dim=1)
    E[torch.from_numpy(rows == 0)] = 0
    P[..., 6] = (E @ E.T).numpy()
    P[np.arange(m), np.arange(m)] = 0
    gold = set(gold)
    return dict(static=static, P=P, gold=np.array([v in gold for v in sel]), n_gold=len(gold))


class Batch:
    """Padded tensors for a list of issues, on the device."""

    def __init__(self, items, keys):
        N, S, Fp = len(items), items[0]["static"].shape[1], len(PAIRS)
        self.keys = keys
        self.static = torch.zeros(N, M, S)
        self.P = torch.zeros(N, M, M, Fp, dtype=torch.float16)
        self.valid = torch.zeros(N, M, dtype=torch.bool)
        self.gold = torch.zeros(N, M, dtype=torch.bool)
        for i, it in enumerate(items):
            m = len(it["static"])
            self.static[i, :m] = torch.from_numpy(it["static"])
            self.P[i, :m, :m] = torch.from_numpy(it["P"]).half()
            self.valid[i, :m] = True
            self.gold[i, :m] = torch.from_numpy(it["gold"])
        self.n_gold = torch.tensor([it["n_gold"] for it in items])
        for k in ("static", "P", "valid", "gold", "n_gold"):
            setattr(self, k, getattr(self, k).to(device))

    def __len__(self):
        return len(self.keys)

    def subset(self, idx):
        b = object.__new__(Batch)
        idx_t = torch.as_tensor(idx, device=device)
        b.keys = [self.keys[i] for i in idx]
        for k in ("static", "P", "valid", "gold", "n_gold"):
            setattr(b, k, getattr(self, k)[idx_t])
        return b


def load(scores_name, seed, variant, emb_variant, splits=("val", "test")):
    S = torch.load(data.RESULTS / "scores" / f"{scores_name}_s{seed}.pt", weights_only=False)
    table = torch.load(data.PREPARED / "qc_table.pt")
    out = {s: ([], []) for s in splits}
    for repo in data.REPOS:
        keys = node_keys(repo)
        graphs = data.load_graphs(repo, variant)
        emb_graphs = graphs if emb_variant == variant else data.load_graphs(repo, emb_variant)
        for split in splits:
            for g, ge in zip(graphs[split], emb_graphs[split]):
                assert g.issue_id == ge.issue_id
                ids, sc, gold = S[split][(repo, g.issue_id)]
                emb_row = dict(zip(ge.original_node_id.tolist(), ge.x[:, -2].long().tolist()))
                out[split][0].append(issue_item(g, np.asarray(ids), np.asarray(sc, dtype=np.float64), gold,
                                                keys, emb_row, table))
                out[split][1].append((repo, g.issue_id))
    return {s: Batch(items, k) for s, (items, k) in out.items()}


# ---------------------------------------------------------------- decoder
class Decoder(nn.Module):
    def __init__(self, n_static, hidden=64):
        super().__init__()
        n_in = n_static + 2 * len(PAIRS) + 3
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.stop = nn.Sequential(nn.Linear(3 + 4, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b, relmax, relmean, glob, allowed):
        x = torch.cat([b.static, relmax, relmean, glob[:, None].expand(-1, M, -1)], -1)
        cand = self.scale * b.static[..., 0] + self.mlp(x).squeeze(-1)
        cand = cand.masked_fill(~allowed, float("-inf"))
        top = cand.detach().topk(3, dim=1).values.clamp(min=-20)
        zsel = torch.where(allowed | ~b.valid, 0.0, b.static[..., 0]).sum(1, keepdim=True) / \
            ((~allowed & b.valid).sum(1, keepdim=True) + 1)
        stop = self.stop(torch.cat([glob, top, zsel], 1)).squeeze(-1)
        return cand, stop


def greedy_scorer(pair, beta):
    def score(b, relmax, relmean, glob, allowed):
        cand = b.static[..., 0] + beta * relmax[..., pair]
        return cand.masked_fill(~allowed, float("-inf")), torch.full((len(b),), float("-inf"), device=device)
    return score


def rollout(score_fn, b, C, train=False, allow_stop=False, temp=1.0):
    """C: [N] budgets. Returns (selected [N, M], summed loss, number of loss terms)."""
    N = len(b)
    rows = torch.arange(N, device=device)
    selected = torch.zeros(N, M, dtype=torch.bool, device=device)
    relmax = torch.zeros(N, M, len(PAIRS), device=device)
    relsum = torch.zeros_like(relmax)
    done = torch.zeros(N, dtype=torch.bool, device=device)
    loss, terms = 0.0, 0
    Cf = C.float()
    for t in range(int(C.max())):
        allowed = b.valid & ~selected
        active = (t < C) & ~done & allowed.any(1)
        if not active.any():
            break
        glob = torch.stack([t / Cf, torch.log1p((Cf - t).clamp(min=0)), torch.full_like(Cf, np.log1p(t))], 1)
        cand, stop = score_fn(b, relmax, relsum / max(t, 1), glob, allowed)
        if train:
            remaining = b.gold & ~selected
            logits = torch.cat([cand, stop[:, None]], 1)
            target = torch.cat([remaining, ~remaining.any(1, keepdim=True)], 1)
            lp = torch.logsumexp(logits.masked_fill(~target, float("-inf")), 1) - torch.logsumexp(logits, 1)
            loss = loss - (lp * active).sum()
            terms += int(active.sum())
            safe = cand.detach().masked_fill(~allowed.any(1, keepdim=True), 0.0)  # rows with nothing left
            pick = torch.distributions.Categorical(logits=safe / temp).sample()
        else:
            pick = cand.argmax(1)
            if allow_stop:
                done = done | (active & (stop > torch.logsumexp(cand, 1)))  # p(STOP) > 0.5
                active = active & ~done
        add = active.nonzero().flatten()
        p = pick[add]
        selected[add, p] = True
        Pp = b.P[add, p].float()
        relmax[add] = torch.maximum(relmax[add], Pp)
        relsum[add] = relsum[add] + Pp
    return selected, loss, terms


def complete(b, selected):
    return ((selected & b.gold).sum(1) == b.n_gold).float().cpu().numpy()


def evaluate(score_fn, b):
    with torch.no_grad():
        return {K: complete(b, rollout(score_fn, b, torch.full((len(b),), K, device=device))[0]) for K in BUDGETS}


def topk(b):
    return {K: ((b.gold[:, :K] & b.valid[:, :K]).sum(1) == b.n_gold).float().cpu().numpy() for K in BUDGETS}


def train(b, epochs, seed, eval_b=None, lr=3e-3, batch=64):
    """Returns the decoder after `max(epochs)` epochs and, if eval_b is given, {epoch: {K: complete}}."""
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    model = Decoder(b.static.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    curve = {}
    for ep in range(max(epochs) + 1):
        if eval_b is not None and ep in epochs:
            model.eval()
            curve[ep] = evaluate(model, eval_b)
        if ep == max(epochs):
            break
        model.train()
        for idx in np.array_split(gen.permutation(len(b)), max(1, len(b) // batch)):
            sb = b.subset(idx)
            C = torch.as_tensor(gen.choice(BUDGETS, len(idx)), device=device)
            _, loss, terms = rollout(model, sb, C, train=True)
            opt.zero_grad()
            (loss / max(terms, 1)).backward()
            opt.step()
    model.eval()
    return model, curve


def pick_epochs(b, seed, folds=5):
    """5-fold CV inside the training issues: epoch count maximising all@20 + all@50."""
    fold = np.random.default_rng(seed).permutation(len(b)) % folds
    res = {e: {K: [] for K in BUDGETS} for e in EPOCHS}
    for f in range(folds):
        _, curve = train(b.subset(np.flatnonzero(fold != f)), EPOCHS, seed, b.subset(np.flatnonzero(fold == f)))
        for e, r in curve.items():
            for K in BUDGETS:
                res[e][K].append(r[K])
    score = {e: np.concatenate(r[20]).mean() + np.concatenate(r[50]).mean() for e, r in res.items()}
    return max(score, key=score.get), score


def pick_greedy(b):
    best, arg = -1, None
    for pair in range(len(PAIRS)):
        for beta in (-1.0, -0.5, 0.25, 0.5, 1.0, 2.0):
            r = evaluate(greedy_scorer(pair, beta), b)
            s = r[20].mean() + r[50].mean()
            if s > best:
                best, arg = s, (pair, beta)
    return arg


def adaptive(model, b_val, b_test):
    """Decoder with STOP (max budget 50) vs Top-K / threshold at the same mean set size."""
    out = {}
    with torch.no_grad():
        for name, bb in (("val", b_val), ("test", b_test)):
            sel = rollout(model, bb, torch.full((len(bb),), 50, device=device), allow_stop=True)[0]
            out[name] = (sel.sum(1).float().cpu().numpy(), complete(bb, sel))
    size_val = out["val"][0].mean()
    # threshold on z, chosen on val so that the mean set size matches the decoder's
    taus = np.linspace(-1, 6, 141)

    def thr(bb, tau):
        s = (bb.static[..., 0] >= tau) & bb.valid
        s[:, 50:] = False
        return s.sum(1).float().cpu().numpy(), complete(bb, s)
    tau = min(taus, key=lambda t: abs(thr(b_val, t)[0].mean() - size_val))
    return dict(dec_size=out["test"][0], dec_complete=out["test"][1], thr=thr(b_test, tau))


# ---------------------------------------------------------------- main
def ci(a, b, n=2000, seed=0):
    d = (b - a) * 100
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{d.mean():+.1f}{'*' if lo > 0 or hi < 0 else ' '} [{lo:+.1f},{hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="results/scores/<this>_s<seed>.pt")
    ap.add_argument("--variant", required=True, help="graph variant the encoder was trained on")
    ap.add_argument("--emb-variant", help="variant with the query_embeddings columns (default: --variant)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    rows, adapt = [], []
    for seed in range(args.seeds):
        t0 = time.time()
        B = load(args.scores, seed, args.variant, args.emb_variant or args.variant)
        val, test = B["val"], B["test"]
        ep, cv = pick_epochs(val, seed)
        model, _ = train(val, (ep,), seed)
        pair, beta = pick_greedy(val)
        res = {"topk": topk(test), "decoder": evaluate(model, test), "greedy": evaluate(greedy_scorer(pair, beta), test)}
        for method, r in res.items():
            for K, v in r.items():
                rows += [dict(seed=seed, repo=k[0], issue_id=k[1], method=method, K=K, complete=c)
                         for k, c in zip(test.keys, v)]
        a = adaptive(model, val, test)
        adapt.append(dict(seed=seed, size=a["dec_size"].mean(), decoder=a["dec_complete"].mean(),
                          thr_size=a["thr"][0].mean(), threshold=a["thr"][1].mean(),
                          **{f"topk@{K}": res["topk"][K].mean() for K in BUDGETS}))
        print(f"seed {seed}: CV epochs {ep} (cv score by epoch " +
              ", ".join(f"{e}:{s:.3f}" for e, s in cv.items()) + f"), greedy {PAIRS[pair]} beta={beta} "
              f"({time.time() - t0:.0f}s)", flush=True)
    d = pd.DataFrame(rows)
    out = data.RESULTS / "decoder"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f"{args.name}.csv", index=False)
    d = d[d.repo.isin(data.BIG)]
    per = d.groupby(["method", "K", "repo", "issue_id"]).complete.mean()
    print(f"\n##### {args.name}: all@K on {per.loc['topk', 5].size} test issues (mean of {args.seeds} seeds), "
          f"difference vs Top-K [95% CI]")
    for K in BUDGETS:
        base = per.loc["topk", K].to_numpy()
        line = f"K={K:2d}  Top-K {100 * base.mean():5.1f}"
        for m in ("greedy", "decoder"):
            v = per.loc[m, K].to_numpy()
            line += f" | {m} {100 * v.mean():5.1f} {ci(base, v)}"
        print(line)
    a = pd.DataFrame(adapt).mean(numeric_only=True)
    ks, tk = np.array(BUDGETS), np.array([a[f"topk@{K}"] for K in BUDGETS])
    print(f"With STOP (max 50): mean set size {a['size']:.1f}, complete {100 * a['decoder']:.1f} | "
          f"threshold at size {a['thr_size']:.1f}: {100 * a['threshold']:.1f} | "
          f"Top-K interpolated at size {a['size']:.1f}: {100 * np.interp(a['size'], ks, tk):.1f}")


if __name__ == "__main__":
    main()
