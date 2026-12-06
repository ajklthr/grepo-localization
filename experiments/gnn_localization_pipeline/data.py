"""GREPO data: download, loading, per-issue graphs, the chronological split and shared helpers.

Leakage rules (everything a model sees must be available when the issue is opened):
  - nodes/edges are used only if alive at issue time (start <= t < end);
  - never use endtimestamp as a feature (gold nodes are replaced right after the fix, so it leaks the label);
  - never use tarfiles_ids, PR file patches or issue comments (they contain the fix).

Base node features (12 columns, every issue graph):
   0-4  node type one-hot (dir, other file, py file, class, function)
   5    is extractor anchor            6  is inferer anchor
   7    inferer vote share (fraction of the rewritten queries whose top-15 contains the node)
   8    inferer best-rank score: 1 - best rank / 15
   9    log1p(age) / 10                10 log1p(prior versions) / 3     11 log1p(degree in the issue graph) / 5

usage: python data.py --download [--embeddings] --repos csvkit streamlink dvc pylint
       python data.py --onehop --repos ...        (builds <repo>_onehop.pt, the baseline pools)
Paths: GREPO_RAW (default data/raw), GREPO_PREPARED (data/prepared), GREPO_RESULTS (results).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from safetensors.torch import load_file
from torch.nn.functional import one_hot
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("GREPO_RAW", HERE / "data" / "raw"))
PREPARED = Path(os.environ.get("GREPO_PREPARED", HERE / "data" / "prepared"))
RESULTS = Path(os.environ.get("GREPO_RESULTS", HERE / "results"))

REPOS = ["csvkit", "streamlink", "dvc", "pylint"]
BIG = ["streamlink", "dvc", "pylint"]  # pooled test set; csvkit trains but has only 13 test issues
CANDIDATE_TYPES = torch.tensor([3, 4])  # class, function
NUM_RELATIONS = 8  # raised by train.py when a graph adds edge types (past issues 8/9, walk 10/11, tests 12/13)

API = "https://modelscope.cn/api/v1/datasets/qingpingmomo/Grepo/repo"
REWRITER = "03_graph_feature_construction/rewriter"
NODE_EMB = "04_node_content_embeddings/get_content_embedding"
QUERY_EMB = "05_query_embeddings/query_embeddings_output_{repo}/issue_query_embeddings.safetensors"
SAVEDATA = "01_graph_construction/savedata/repos/{repo}/"


# ---------------------------------------------------------------- download
@lru_cache(maxsize=1)
def manifest():
    files, page = {}, 1
    while True:
        params = urlencode(dict(Revision="master", Recursive="true", PageNumber=page, PageSize=1000))
        with urlopen(f"{API}/tree?{params}", timeout=60) as r:
            data = json.load(r)["Data"]
        files.update({e["Path"]: e for e in data["Files"] if e["Type"] == "blob"})
        if not data["Files"] or page * 1000 >= data["TotalCount"]:
            return files
        page += 1


def _sha_ok(path, item):
    if not path.is_file() or path.stat().st_size != item["Size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == item["Sha256"]


def fetch(remote, workers=8, chunk=64 << 20):
    """Download one release file (parallel range requests for large files), verify size + SHA-256."""
    target, ok = RAW / remote, RAW / (remote + ".ok")
    if target.is_file() and ok.is_file():
        return target
    item = manifest()[remote]
    if not _sha_ok(target, item):
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{API}?{urlencode(dict(Revision='master', FilePath=remote), safe='/')}"
        size, t0 = item["Size"], time.time()

        def get_range(start):
            end = min(start + chunk, size) - 1
            for attempt in range(5):
                try:
                    with urlopen(Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=300) as r:
                        data = r.read()
                    if len(data) != end - start + 1:
                        raise IOError("short read")
                    with target.open("r+b") as f:
                        f.seek(start)
                        f.write(data)
                    return
                except Exception:
                    time.sleep(2 * (attempt + 1))
            raise IOError(f"range {start}-{end} failed")

        if size > chunk:
            with target.open("wb") as f:
                f.truncate(size)
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(get_range, range(0, size, chunk)))
        else:
            with urlopen(url, timeout=300) as r, target.open("wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
        if not _sha_ok(target, item):
            target.unlink(missing_ok=True)
            raise ValueError(f"checksum mismatch: {remote}")
        print(f"  {remote}: {size / 1e6:.0f} MB in {(time.time() - t0) / 60:.1f} min", flush=True)
    ok.touch()
    return target


def download_repo(repo, embeddings=False):
    """Graph, anchors, rewritten queries, node code text; with embeddings also node and query embeddings
    (the node embeddings are large: ~17 GB for pylint)."""
    remotes = [f"01_graph_construction/pyggraph/{repo}.timed.pt", f"{REWRITER}/{repo}/anchor_node.json",
               f"{REWRITER}/{repo}/rewriter_output_post.json"]
    remotes += sorted(p for p in manifest() if p.startswith(SAVEDATA.format(repo=repo)) and p.endswith(".arrow"))
    if embeddings:
        remotes += [QUERY_EMB.format(repo=repo), f"{NODE_EMB}/{repo}/{repo}_embedding_index.json",
                    f"{NODE_EMB}/{repo}/{repo}_embeddings.safetensors"]
    for remote in remotes:
        fetch(remote, workers=16 if remote.endswith("_embeddings.safetensors") else 8)


# ---------------------------------------------------------------- repo-level loading
@lru_cache(maxsize=4)
def load_repo(repo):
    """(graph, anchors, rewritten queries, version depth). The .pt file is pickle-based: only load files
    that were verified against the official manifest (download_repo does that)."""
    graph = torch.load(RAW / f"01_graph_construction/pyggraph/{repo}.timed.pt", map_location="cpu", weights_only=False)
    anchors = json.loads((RAW / f"{REWRITER}/{repo}/anchor_node.json").read_text(encoding="utf-8"))
    queries = json.loads((RAW / f"{REWRITER}/{repo}/rewriter_output_post.json").read_text(encoding="utf-8"))
    return graph, anchors, queries, version_depth(graph)


def version_depth(graph):
    """Number of earlier versions behind each node (edge type 6: newer -> older)."""
    n = graph.type.numel()
    src, dst = graph.edge_index.long()
    m = graph.edge_attr.flatten().long() == 6
    prev = torch.full((n,), -1, dtype=torch.long)
    prev[src[m]] = dst[m]
    prev_l, depth = prev.tolist(), [0] * n
    for v in torch.argsort(graph.starttimestamp.flatten(), stable=True).tolist():  # older versions first
        if prev_l[v] >= 0:
            depth[v] = depth[prev_l[v]] + 1
    return torch.tensor(depth)


@lru_cache(maxsize=4)
def lineage(repo):
    """Lineage id per node: the node followed back through its version chain, so one function is one id
    across versions (GREPO re-versions a whole file whenever any part of it changes)."""
    g, _, _, _ = load_repo(repo)
    n = g.type.numel()
    src, dst = g.edge_index.long()
    m = g.edge_attr.flatten().long() == 6
    prev = torch.full((n,), -1, dtype=torch.long)
    prev[src[m]] = dst[m]
    lin, prev_l = list(range(n)), prev.tolist()
    for v in torch.argsort(g.starttimestamp.flatten(), stable=True).tolist():
        if prev_l[v] >= 0:
            lin[v] = lin[prev_l[v]]
    return torch.tensor(lin)


def active_nodes(graph, t):
    start, end = graph.starttimestamp.flatten(), graph.endtimestamp.flatten()
    return (start <= int(t)) & (int(t) < end)


def _flatten(value):
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        return [i for item in value for i in _flatten(item)]
    return []


def issue_table(repo):
    """One record per issue: time, gold node ids, extractor anchors, inferer anchor lists. GREPO stores inferer
    anchors as positions in the ascending list of nodes alive at issue time; they are mapped to node ids here."""
    graph, anchors, _, _ = load_repo(repo)
    rows = []
    for issue_id, a in anchors.items():
        gold = sorted(set(a.get("patch_related_node_ids") or []))
        if not gold:
            continue
        alive_ids = torch.nonzero(active_nodes(graph, a["issue_time"])).flatten()
        inf_lists = [[int(alive_ids[i]) for i in _flatten(lst) if 0 <= i < alive_ids.numel()]
                     for lst in a.get("inferer_anchor_nodes") or []]
        rows.append(dict(repo=repo, issue_id=int(issue_id), time=int(a["issue_time"]), gold=gold,
                         ext=sorted(set(a.get("extractor_anchor_nodes") or [])), inf_lists=inf_lists))
    return pd.DataFrame(rows).sort_values(["time", "issue_id"]).reset_index(drop=True)


def chronological_split(issues, test_frac=0.2, val_frac=0.2):
    """Per repo: the latest 20% of issue times are test, the latest 20% of the rest are val (64/16/20)."""
    def cutoff(times, frac):
        return times[min(len(times) - 1, max(1, int(frac * len(times))))]

    out = []
    for _, rows in issues.groupby("repo", sort=False):
        times = sorted(rows["time"].unique())
        t_test = cutoff(times, 1 - test_frac)
        train_times = [t for t in times if t < t_test]
        t_val = cutoff(train_times, 1 - val_frac) if len(train_times) >= 2 else None
        for row in rows.to_dict("records"):
            t = row["time"]
            out.append({**row, "split": "test" if t >= t_test else ("val" if t_val is not None and t >= t_val else "train")})
    return pd.DataFrame(out)


def split_records(repo):
    """{split: [issue records]} in time order."""
    s = chronological_split(issue_table(repo))
    return {k: s[s.split == k].to_dict("records") for k in ("train", "val", "test")}


# ---------------------------------------------------------------- per-issue graph
def make_issue_graph(issue, hops=1, extra=None):
    """Candidate pool for one issue: GREPO's extractor + inferer anchors expanded `hops` times over the graph
    alive at issue time. `extra` node ids (e.g. BM25 hits) are added without expansion, together with their
    direct containers (class / file), so they attach to the code structure. Candidates = class/function nodes."""
    graph, _, _, vdepth = load_repo(issue["repo"])
    n = graph.type.numel()
    alive = active_nodes(graph, issue["time"])

    def live(ids):
        ids = torch.tensor(sorted(set(ids)), dtype=torch.long)
        ids = ids[(ids >= 0) & (ids < n)]
        return ids[alive[ids]]

    ext = live(issue["ext"])
    inf_lists = issue["inf_lists"]
    inf = live([v for lst in inf_lists for v in lst])
    seeds = torch.cat([ext, inf]).unique()

    src, dst = graph.edge_index.long()
    keep = alive[src] & alive[dst]
    edges, etypes = graph.edge_index[:, keep].long(), graph.edge_attr.flatten()[keep].long()

    selected = seeds
    for _ in range(hops if seeds.numel() else 0):
        l, r = edges
        selected = torch.cat([selected, l[torch.isin(r, selected)], r[torch.isin(l, selected)]]).unique()
    if extra is not None and len(extra):
        add = live(extra)
        contains = etypes == 0  # parent -> child
        parents = edges[0, contains][torch.isin(edges[1, contains], add)]
        selected = torch.cat([selected, add, parents]).unique()

    local_edges, local_types = subgraph(selected, edges, edge_attr=etypes, relabel_nodes=True, num_nodes=n)
    m = selected.numel()
    node_type = graph.type.flatten()[selected].long()

    pos = {int(v): i for i, v in enumerate(selected.tolist())}
    votes, best = torch.zeros(m), torch.full((m,), 15.0)
    for lst in inf_lists:
        seen = set()
        for rank, v in enumerate(lst):
            if v in pos and v not in seen:
                seen.add(v)
                votes[pos[v]] += 1
                best[pos[v]] = min(best[pos[v]], rank)
    nq = max(len(inf_lists), 1)
    inf_rank = torch.where(votes > 0, 1 - best / 15, torch.zeros(m))
    age = (issue["time"] - graph.starttimestamp.flatten()[selected]).clamp(min=0).float()
    deg = torch.zeros(m)
    if local_edges.numel():
        deg.index_add_(0, local_edges[0], torch.ones(local_edges.size(1)))
        deg.index_add_(0, local_edges[1], torch.ones(local_edges.size(1)))

    x = torch.cat([
        one_hot(node_type, 5).float(),
        torch.isin(selected, ext).float().unsqueeze(1),
        torch.isin(selected, inf).float().unsqueeze(1),
        (votes / nq).unsqueeze(1),
        inf_rank.unsqueeze(1),
        (torch.log1p(age) / 10).unsqueeze(1),
        (torch.log1p(vdepth[selected].float()) / 3).unsqueeze(1),
        (torch.log1p(deg) / 5).unsqueeze(1),
    ], dim=1)
    cand = torch.isin(node_type, CANDIDATE_TYPES)
    gold_all = torch.tensor(issue["gold"], dtype=torch.long)
    y = torch.isin(selected, gold_all) & cand
    return Data(x=x, edge_index=local_edges, edge_type=local_types, y=y.float(), candidate_mask=cand,
                original_node_id=selected, gold_ids=gold_all, gold_size=len(issue["gold"]),
                issue_id=issue["issue_id"], repo=issue["repo"])


# ---------------------------------------------------------------- cached graph sets
def cache_path(repo, variant):
    return PREPARED / f"{repo}_{variant}.pt"


def load_graphs(repo, variant):
    """{split: [issue graphs]} for one pool / feature variant (see run_all.sh for the variants)."""
    return torch.load(cache_path(repo, variant), weights_only=False)


def save_graphs(graphs, repo, variant):
    PREPARED.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, cache_path(repo, variant))


def coverage(graphs):
    """Share of issues whose whole gold set is in the candidate pool (the ceiling for all@K)."""
    return float(np.mean([int(g.y.sum()) == g.gold_size for g in graphs]))


# ---------------------------------------------------------------- node text, test code, embeddings
TEST = re.compile(r"(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")


def read_arrow(paths):
    tables = []
    for p in paths:
        with pa.memory_map(str(p)) as src:
            try:
                tables.append(pa.ipc.open_stream(src).read_all())
            except pa.ArrowInvalid:
                tables.append(pa.ipc.open_file(src).read_all())
    return pa.concat_tables(tables)


@lru_cache(maxsize=4)
def node_table(repo):
    """GREPO's per-node records: columns id (= node index), path, name (".Class.method"), type, attr (JSON with code)."""
    t = read_arrow(sorted((RAW / SAVEDATA.format(repo=repo)).glob("*.arrow")))
    assert t.column("id").to_pylist() == list(range(t.num_rows))
    return t


@lru_cache(maxsize=4)
def node_info(repo):
    """(file path per node, short name per node, is_test per node). Test = under tests/ test/ testing/, test_*.py,
    *_test.py, conftest.py, or a name starting with 'test'."""
    t = node_table(repo)
    files = [p or "" for p in t.column("path").to_pylist()]
    names = [(n or "").split(".")[-1] for n in t.column("name").to_pylist()]
    is_test = np.array([bool(TEST.search(f)) or n.lower().startswith("test") for f, n in zip(files, names)])
    return files, names, is_test


class NodeEmbeddings:
    """Reads rows of a released *_embeddings.safetensors (4096-dim) without loading the whole file into RAM."""
    DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16}

    def __init__(self, repo):
        emb = RAW / NODE_EMB / repo / f"{repo}_embeddings.safetensors"
        with open(emb, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            meta = json.loads(f.read(n))["embeddings"]
        self.bf16 = meta["dtype"] == "BF16"
        self.data = np.memmap(emb, dtype=self.DTYPES[meta["dtype"]], mode="r",
                              offset=8 + n + meta["data_offsets"][0], shape=tuple(meta["shape"]))
        index = json.loads((RAW / NODE_EMB / repo / f"{repo}_embedding_index.json").read_text(encoding="utf-8"))
        ids = index["node_ids"] if isinstance(index, dict) else index
        self.row_of = {int(v): i for i, v in enumerate(ids)}

    def get(self, node_ids):
        """(found node ids, float32 tensor [k, d]) in the order given."""
        found = [v for v in node_ids if v in self.row_of]
        rows = np.array([self.row_of[v] for v in found], dtype=np.int64)
        order = np.argsort(rows)
        block = np.asarray(self.data[rows[order]]) if len(rows) else np.zeros((0, self.data.shape[1]))
        t = torch.from_numpy(block.astype(np.int32) << 16).view(torch.float32) if self.bf16 \
            else torch.from_numpy(block.astype(np.float32))
        out = torch.empty_like(t)
        out[torch.from_numpy(order)] = t
        return torch.tensor(found, dtype=torch.long), out


def query_embeddings(repo):
    """{issue_id: [n_queries, 4096]} GREPO's embeddings of the rewritten queries."""
    raw = load_file(str(RAW / QUERY_EMB.format(repo=repo)))
    return {int(k.removeprefix("issue_")): v for k, v in raw.items()}


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="+", default=REPOS)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--embeddings", action="store_true", help="also download node + query embeddings (large)")
    ap.add_argument("--onehop", action="store_true", help="build the 1-hop anchor pools (<repo>_onehop.pt)")
    args = ap.parse_args()
    for repo in args.repos:
        if args.download:
            download_repo(repo, args.embeddings)
        if args.onehop:
            t0 = time.time()
            graphs = {s: [make_issue_graph(r, hops=1) for r in recs] for s, recs in split_records(repo).items()}
            save_graphs(graphs, repo, "onehop")
            print(f"{repo}: onehop pools, issues " + ", ".join(f"{s} {len(g)}" for s, g in graphs.items()) +
                  f"; test coverage {coverage(graphs['test']):.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
