"""Rankers, losses, training loop and the ranking metric.

Every model scores each candidate (class / function) node of an issue graph; candidates are ranked by score.
Metric: all@K = 1 if the issue's COMPLETE gold set is in the top K (worst gold rank <= K), else 0.
Ties are broken at random (seeded), so a constant scorer gets chance-level results.

Encoders (kind):
  mlp    no message passing (per-node MLP on the features)          gat    GATConv, 4 heads
  appnp  MLP, then PPR propagation of the scores (K=10, alpha=0.1)  rgcn   RGCNConv over the edge types
  sage   GraphSAGE
  qc-<enc>   query-conditioned encoder (QCRanker): the node input also gets a learned interaction between the
             node's code embedding and the issue embedding; qcf-<enc> also FiLM-conditions every layer on the issue.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import APPNP, GATConv, RGCNConv, SAGEConv

import data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- metric
def ranking(ids, scores, rng):
    """Candidate ids, best first; ties broken at random."""
    perm = rng.permutation(len(scores))
    return ids[perm[np.argsort(-scores[perm], kind="stable")]]


def worst_rank(ids, scores, gold, rng):
    """Rank (1 = best) of the lowest-ranked gold node; inf if some gold node is not a candidate."""
    pos = {v: r + 1 for r, v in enumerate(ranking(ids, scores, rng).tolist())}
    return max(pos.get(v, np.inf) for v in gold)


def all_at(worst, k):
    return (np.asarray(worst) <= k).astype(float)


# ---------------------------------------------------------------- encoders
class Ranker(nn.Module):
    def __init__(self, in_dim, kind="gat", hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        dims = [in_dim] + [hidden] * layers
        make = {
            "mlp": lambda a, b: nn.Linear(a, b),
            "appnp": lambda a, b: nn.Linear(a, b),
            "sage": lambda a, b: SAGEConv(a, b),
            "gat": lambda a, b: GATConv(a, b // 4, heads=4),
            "rgcn": lambda a, b: RGCNConv(a, b, num_relations=data.NUM_RELATIONS),
        }[kind]
        self.inp = nn.Linear(in_dim, hidden)  # residual input projection
        self.layers = nn.ModuleList(make(a, b) for a, b in zip(dims, dims[1:]))
        self.out = nn.Linear(hidden, 1)
        self.prop = APPNP(K=10, alpha=0.1) if kind == "appnp" else None

    def layer(self, l, h, edge_index, edge_type):
        if self.kind in ("mlp", "appnp"):
            return self.layers[l](h)
        if self.kind == "rgcn":
            return self.layers[l](h, edge_index, edge_type)
        return self.layers[l](h, edge_index)

    def head(self, h, h0, edge_index):
        out = self.out(h + h0)
        if self.prop is not None:
            out = self.prop(out, edge_index)
        return out.squeeze(-1)

    def forward(self, x, edge_index, edge_type):
        h = x
        for l in range(len(self.layers)):
            h = F.dropout(F.relu(self.layer(l, h, edge_index, edge_type)), self.dropout, self.training)
        return self.head(h, self.inp(x), edge_index)


class QCRanker(nn.Module):
    """Query-conditioned encoder. The last two x columns are (emb_idx, q_idx) into query_embeddings.py's table:
      e_v = code embedding of node v (for a past-issue node: that past issue's embedding),  q = this issue's embedding
      u_v = (A e_v) * (B q)  (low-rank bilinear interaction, rank r),  plus cos(e_v, q)
    [x_v, u_v, cos] is the input of a plain Ranker. kind qcf-<enc> adds FiLM per layer: h <- h * (1 + gamma_l(q)) + beta_l(q)."""
    _table = None

    def __init__(self, in_dim, kind, hidden=64, layers=2, dropout=0.2, rank=32, emb_dropout=0.1):
        super().__init__()
        prefix, enc = kind.split("-", 1)
        d = self.table().shape[1]
        self.emb_dropout, self.hidden, self.n_layers = emb_dropout, hidden, layers
        self.pe, self.pq = nn.Linear(d, rank), nn.Linear(d, rank)
        self.ranker = Ranker(in_dim - 2 + rank + 1, enc, hidden, layers, dropout)
        self.film = nn.Linear(d, 2 * hidden * layers) if prefix == "qcf" else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)  # start as the plain encoder
            nn.init.zeros_(self.film.bias)

    @classmethod
    def table(cls):
        if cls._table is None:
            from query_embeddings import TABLE
            cls._table = torch.load(data.PREPARED / TABLE).to(device)
        return cls._table

    def forward(self, x, edge_index, edge_type):
        T = self.table()
        e = F.normalize(T[x[:, -2].long()].float(), dim=1)
        q = F.normalize(T[x[:, -1].long()].float(), dim=1)
        cos = (e * q).sum(1, keepdim=True)
        u = self.pe(F.dropout(e, self.emb_dropout, self.training)) * self.pq(F.dropout(q, self.emb_dropout, self.training))
        z = torch.cat([x[:, :-2], u, cos], 1)
        r = self.ranker
        film = self.film(q).view(-1, self.n_layers, 2, self.hidden) if self.film is not None else None
        h = z
        for l in range(self.n_layers):
            h = r.layer(l, h, edge_index, edge_type)
            if film is not None:
                h = h * (1 + film[:, l, 0]) + film[:, l, 1]
            h = F.dropout(F.relu(h), r.dropout, r.training)
        return r.head(h, r.inp(z), edge_index)


def make_model(kind, in_dim, hidden=64, layers=2):
    if kind.startswith(("qc-", "qcf-")):
        return QCRanker(in_dim, kind, hidden, layers)
    return Ranker(in_dim, kind, hidden, layers)


# ---------------------------------------------------------------- losses
def list_loss(logits, y, cand, batch):
    """Listwise softmax cross-entropy per issue: every gold candidate should win a softmax over the issue's pool."""
    losses = []
    for gi in batch[cand].unique():
        m = cand & (batch == gi)
        s, t = logits[m], y[m] > 0
        if t.any():
            losses.append(-(s[t] - torch.logsumexp(s, 0)).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0


# ---------------------------------------------------------------- scoring and training
@torch.no_grad()
def score(model, graphs):
    """[(issue graph, candidate ids, candidate scores)] for a list of graphs."""
    model.eval()
    out = []
    for start in range(0, len(graphs), 128):
        chunk = graphs[start:start + 128]
        b = next(iter(DataLoader(chunk, batch_size=len(chunk)))).to(device)
        logits = model(b.x, b.edge_index, b.edge_type).cpu()
        for i, g in enumerate(chunk):
            c = g.candidate_mask
            out.append((g, g.original_node_id[c].numpy(), logits[int(b.ptr[i]):int(b.ptr[i + 1])][c].numpy()))
    return out


def val_metric(model, graphs, seed=0):
    """Early-stopping criterion: mean recall@10 + mean all@20 on validation issues."""
    rng = np.random.default_rng(seed)
    rec, full = [], []
    for g, ids, s in score(model, graphs):
        gold = set(g.gold_ids.tolist())
        ranked = ranking(ids, s, rng)
        rec.append(len(gold & set(ranked[:10].tolist())) / g.gold_size)
        full.append(gold <= set(ranked[:20].tolist()))
    return np.mean(rec) + np.mean(full)


def train_model(kind, train_g, val_g, seed, epochs=150, lr=3e-3, hidden=64, layers=2, patience=30, loss="bce"):
    """BCE on candidates (positive class re-weighted), optionally + listwise loss; Adam; early stopping on val."""
    torch.manual_seed(seed)
    model = make_model(kind, train_g[0].num_node_features, hidden, layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    cand = sum(int(g.candidate_mask.sum()) for g in train_g)
    pos = sum(int(g.y[g.candidate_mask].sum()) for g in train_g)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((cand - pos) / max(pos, 1), device=device))
    loader = DataLoader(train_g, batch_size=max(4, len(train_g) // 50), shuffle=True,
                        generator=torch.Generator().manual_seed(seed))  # ~50 steps per epoch
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in loader:
            b = b.to(device)
            opt.zero_grad()
            logits = model(b.x, b.edge_index, b.edge_type)
            m = b.candidate_mask
            l = bce(logits[m], b.y[m])
            if loss == "bce+list":
                l = l + list_loss(logits, b.y, m, b.batch)
            l.backward()
            opt.step()
        v = val_metric(model, val_g)
        if v > best:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def result_rows(scored, repo, split, seed, is_test):
    """One row per issue: worst gold rank over all gold, and over non-test gold only (setting B)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g, ids, s in scored:
        gold = g.gold_ids.tolist()
        nt = [v for v in gold if not is_test[v]]
        w = worst_rank(ids, s, gold, rng)
        rows.append(dict(repo=repo, split=split, issue_id=g.issue_id, seed=seed, gold=len(gold), worst_rank=w,
                         worst_rank_nontest=worst_rank(ids, s, nt, rng) if nt else np.nan))
    return pd.DataFrame(rows)
