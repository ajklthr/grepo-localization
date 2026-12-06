"""Train and evaluate the fixed-linking 290-question experiment."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file
import torch

from code_kg import NODE_TYPES, RELATIONS, SnapshotGraph, canonical, checked_snapshot
from node_model import NodeRetriever


DATA = Path(__file__).resolve().parent / "data"
ARTIFACTS = Path(__file__).resolve().parents[2] / "grepo_workspace/csvkit_gnn_rag_290"


# Supervise the evidence-bearing node roles requested by each factual template.
ANSWER_ROLES = {
    "option_declaration_chain": {("declares_option", 0), ("sets", 2)},
    "option_reader_chain": {("sets", 2), ("directly_read_by", 2)},
    "diagnostic_origin": {("contains_diagnostic_site", 0), ("contains_diagnostic_site", 2)},
    "diagnostic_guard": {("controls_diagnostic_site", 0)},
    "option_argument_flow": {("argument_of", 0), ("argument_of", 2)},
    "option_guard_chain": {("contains_call_guarded_by_option", 0), ("contains_call_guarded_by_option", 2)},
    "shared_option_reader": {("sets", 2), ("directly_read_by", 2)},
}


@dataclass
class Question:
    graph: object
    tokens: torch.Tensor
    endpoints: frozenset
    proofs: list


def checked_file(path, expected_digest):
    with path.open("rb") as source:
        actual = file_digest(source, "sha256").hexdigest()
    if actual != expected_digest:
        raise ValueError(f"{path}: SHA-256 {actual} differs from expected {expected_digest}")
    return path


def load_splits(static_kg, vectors, manifest):
    types = {name: index for index, name in enumerate(NODE_TYPES)}
    relations = {name: index for index, name in enumerate(RELATIONS)}
    splits, seen_commits, identifiers = {}, set(), set()
    last_commit_date = None
    for split in ("train", "validation", "test"):
        spec = manifest["splits"][split]
        commits = set(spec["commits"])
        if seen_commits & commits:
            raise ValueError(f"Reused graph snapshots in {split}")
        seen_commits.update(commits)
        snapshots = {commit: checked_snapshot(static_kg, commit) for commit in commits}
        commit_dates = [datetime.fromisoformat(snapshot["committed_at"]) for snapshot in snapshots.values()]
        if last_commit_date is not None and min(commit_dates) <= last_commit_date:
            raise ValueError(f"Graph snapshots in {split} are out of chronological order")
        last_commit_date = max(commit_dates)
        graphs = {commit: SnapshotGraph(snapshot, types, relations) for commit, snapshot in snapshots.items()}
        path = checked_file(DATA / f"{split}.jsonl", spec["sha256"])
        tasks, observed_commits = [], set()
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            identifier, commit = row["id"], row["commit"]
            if identifier in identifiers or commit not in graphs:
                raise ValueError(f"Question {identifier} is duplicated or assigned to the wrong split")
            identifiers.add(identifier)
            observed_commits.add(commit)
            snapshot = graphs[commit]
            answers = row["answers"]
            if not answers or not all(snapshot.supports(answer) for answer in answers):
                raise ValueError(f"Question {identifier} has unverified evidence at {commit}")
            proofs = [frozenset((edge["from"], edge["relation"], edge["to"])
                                for path in answer for edge in path) for answer in answers]
            roles = ANSWER_ROLES[row["kind"]]
            endpoints = frozenset(
                edge[position] for proof in proofs for edge in proof
                for relation, position in roles if edge[1] == relation
            )
            tasks.append(Question(snapshot.view(row["query"]), vectors[row["query"]].float(), endpoints, proofs))
        if len(tasks) != spec["questions"] or observed_commits != commits:
            raise ValueError(f"Split {split} differs from its manifest")
        splits[split] = tasks
    return splits


def node_ranking(task, score):
    if task.graph is None:
        return [], []
    ranked = torch.argsort(score, descending=True, stable=True).tolist()
    first = [task.graph.nodes[index] for index in ranked]
    ranks = [i for i, key in enumerate(first, 1) if key in task.endpoints]
    return first, ranks


def validation_mrr(model, tasks):
    with torch.no_grad():
        scores = [node_ranking(task, model(task))[1] if task.graph else [] for task in tasks]
    return mean(1 / ranks[0] if ranks else 0 for ranks in scores)


def fit(model, train, validation, seed, epochs):
    eligible = [(task, torch.tensor([task.graph.index[key] for key in sorted(task.endpoints) if key in task.graph.index]))
                for task in train if task.graph is not None]
    eligible = [(task, indices) for task, indices in eligible if len(indices)]
    if not eligible:
        raise ValueError("No linked training examples have an evidence endpoint in the subgraph")
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = (-1, 0, None)
    for epoch in range(1, epochs + 1):
        for index in torch.randperm(len(eligible), generator=generator).tolist():
            task, targets = eligible[index]
            optimizer.zero_grad()
            # Uniform target mass across verified endpoints (equivalent to KL up to a constant).
            loss = -model(task).log_softmax(dim=0)[targets].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        current = validation_mrr(model, validation)
        if current > best[0]:
            best = current, epoch, {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best[2])
    return {"validation_mrr": best[0], "epoch": best[1], "eligible_training": len(eligible)}


def fixed_seed_pairs(items):
    groups = defaultdict(list)
    for task, score in items:
        if task.graph is not None:
            groups[id(task.graph)].append((task, score))
    total, correct = 0, 0
    for group in groups.values():
        for (a, sa), (b, sb) in combinations(group, 2):
            a_only = [a.graph.index[key] for key in a.endpoints - b.endpoints if key in a.graph.index]
            b_only = [a.graph.index[key] for key in b.endpoints - a.endpoints if key in a.graph.index]
            if not a_only or not b_only:
                continue
            total += 1
            correct += int(sa[a_only].max() > sa[b_only].max() and sb[b_only].max() > sb[a_only].max())
    return {"pairs": total, "correct_both_directions": correct}


def factual_metrics(tasks, scorer, budget):
    ranks, ranked_tasks = [], []
    linked = subgraph_proof = hits = 0
    partial = []
    with torch.no_grad():
        for task in tasks:
            if task.graph is None:
                ranks.append([])
                partial.append(0)
                continue
            linked += 1
            probability = scorer(task)
            ranked_tasks.append((task, probability))
            ranks.append(node_ranking(task, probability)[1])
            graph_edges = set(task.graph.raw_edges)
            subgraph_proof += int(any(proof <= graph_edges for proof in task.proofs))
            found = {canonical(edge) for path in task.graph.paths(probability, budget) for edge in path}
            hits += int(any(proof <= found for proof in task.proofs))
            partial.append(max((len(found & proof) / len(proof) for proof in task.proofs), default=0))
    return {"questions": len(tasks), "linked": linked, "complete_proof_in_subgraph": subgraph_proof,
            "node_hits_at_1": sum(bool(r and r[0] == 1) for r in ranks),
            "node_hits_at_5": sum(bool(r and r[0] <= 5) for r in ranks),
            "node_mrr": mean(1 / r[0] if r else 0 for r in ranks),
            "complete_proof_hits": hits, "mean_best_proof_edge_recall": mean(partial),
            "same_seed_pairs": fixed_seed_pairs(ranked_tasks)}


def run(static_kg_path, vectors_path, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "csvkit-fixed-linking-290-v1":
        raise ValueError("Expected the fixed-linking 290-question manifest")
    kg_path = checked_file(static_kg_path, manifest["static_kg_sha256"])
    static_kg = json.loads(kg_path.read_text(encoding="utf-8"))
    vectors = load_file(checked_file(vectors_path, manifest["vectors_sha256"]))
    splits = load_splits(static_kg, vectors, manifest)
    relation_vectors = torch.stack([vectors[f"relation:{name}"].float() for name in RELATIONS])

    runs = []
    for reference in manifest["reference"]:
        seed = reference["seed"]
        torch.manual_seed(seed)
        model = NodeRetriever(relation_vectors.shape[1], len(NODE_TYPES), relation_vectors)
        training = fit(model, splits["train"], splits["validation"], seed, manifest["epochs"])
        metrics = factual_metrics(splits["test"], lambda task: model(task).softmax(dim=0), manifest["path_budget"])
        result = {"seed": seed, "training": training, "metrics": metrics}
        runs.append(result)
        print(f"Seed {seed} | test MRR {metrics['node_mrr']:.9f} | "
              f"complete proofs {metrics['complete_proof_hits']}/{metrics['questions']}", flush=True)

    mismatched_seeds = [
        result["seed"] for result, reference in zip(runs, manifest["reference"]) if result != reference
    ]
    summary = {
        "experiment": manifest["format"],
        "split_sizes": {split: len(tasks) for split, tasks in splits.items()},
        "mean_node_mrr": mean(run["metrics"]["node_mrr"] for run in runs),
        "mean_complete_proof_recall": mean(
            run["metrics"]["complete_proof_hits"] / run["metrics"]["questions"] for run in runs
        ),
        "matches_reference": not mismatched_seeds,
        "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if mismatched_seeds:
        raise SystemExit(f"Reference metrics differ for seeds {mismatched_seeds}; see {output}")
    print(f"All per-seed metrics exactly match the reference. Results written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-kg", type=Path, default=ARTIFACTS / "static_code_kg.json")
    parser.add_argument("--vectors", type=Path, default=DATA / "vectors.safetensors")
    parser.add_argument("--output", type=Path, default=DATA.parent / "results.json")
    args = parser.parse_args()
    run(args.static_kg, args.vectors, args.output)
