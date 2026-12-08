"""Load original bug reports and snapshot candidates for text-only retrieval."""

from functools import lru_cache
import json
from pathlib import Path

import torch
from safetensors import safe_open


def text(node):
    return "\n".join(str(node.get(key) or "") for key in ("path", "name", "code"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def generic_cases(manifest, encoder=None):
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            nodes = read_json(manifest.parent / row["nodes"])
            ids = [str(node["id"]) for node in nodes]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate node IDs for {row['issue']}")
            if "vectors" in row:
                with safe_open(manifest.parent / row["vectors"], framework="pt") as file:
                    query, documents = (file.get_tensor(key) for key in ("query", "documents"))
            elif encoder is not None:
                query = encoder.encode([row["report"]], query=True)[0]
                documents = encoder.encode([text(node) for node in nodes])
            else:
                raise ValueError("Supply a vectors file or --encoder for every issue")
            yield row, nodes, query, documents


def grepo_cases(workspace, repo, issue_ids, query_vectors, report_cache=None):
    from grepo_localization.corpus import linked_reports, node_record, read_repository_graph, repo_paths
    from grepo_localization.graphs import active_nodes, embedding_row_index
    import pyarrow.ipc as ipc

    root = workspace / "raw"

    def table(prefix):
        for path in sorted(root.glob(f"{prefix}/*.arrow")):
            with path.open("rb") as handle:
                yield from ipc.open_stream(handle).read_all().to_pylist()

    paths = {key: root / path for key, path in repo_paths(repo).items()}
    rows = list(table(f"02_pr_issue_data/pulldata_re_full_1002/{repo}")) if report_cache is None else None
    graph = read_repository_graph(paths["graph"])
    anchors = read_json(paths["anchors"])
    node_rows = embedding_row_index(paths["embedding_index"])
    nodes = {}
    for row in table(f"01_graph_construction/savedata/repos/{repo}"):
        record = node_record(row)
        if record.text and record.text.strip():
            nodes[row["id"]] = dict(id=row["id"], path=record.path, name=record.name, code=record.text)

    @lru_cache(maxsize=2)
    def snapshot(time):
        live = active_nodes(graph, time).nonzero().flatten().tolist()
        candidates = [nodes[key] for key in live if key in nodes]
        positions = [node_rows[node["id"]] for node in candidates]
        return candidates, torch.nan_to_num(embeddings[positions].float())

    with safe_open(query_vectors, framework="pt") as queries, safe_open(paths["embeddings"], framework="pt") as content:
        embeddings = content.get_slice("embeddings")
        ordered = sorted(issue_ids, key=lambda key: (anchors[str(key)]["issue_time"], key))
        times = sorted({anchors[str(key)]["issue_time"] for key in ordered})
        if len(times) < 2:
            raise ValueError("Need at least two distinct issue times")
        cutoff = times[len(times) // 2]
        for issue in ordered:
            key = str(issue)
            meta = anchors[key]
            gold = meta.get("patch_related_node_ids") or []
            if report_cache is None:
                reports = linked_reports(rows[issue])
            else:
                cached = read_json(report_cache / key / "issue.json")
                if (cached["issue_id"], cached["graph_time"]) != (issue, meta["issue_time"]):
                    raise ValueError(f"Cached report snapshot differs for {repo}#{key}")
                reports = cached["bug_reports"]
            report = "\n\n".join(f"{item.get('title') or ''}\n{item.get('body') or ''}".strip() for item in reports)
            if not report or not gold:
                raise ValueError(f"Missing original report or gold for {repo}#{key}")
            time = meta["issue_time"]
            candidates, vectors = snapshot(time)
            yield dict(repo=repo, issue=issue, snapshot=str(time), report=report, gold=gold,
                       split="dev" if time < cutoff else "test"), candidates, queries.get_tensor(key), vectors
