"""Independent static KG construction and revision-specific evidence traversal."""

import argparse
import ast
from collections import defaultdict, deque
from functools import cached_property
import csv
import json
from pathlib import Path
import re

import torch

from historical_inputs import (
    Snapshot,
    diagnostic_guards,
    diagnostic_sites,
    keyword_flows,
    load_symbols,
    position,
    proof_id,
    site_id,
    verified_cards,
)


STRUCTURAL = {"contains", "implemented_by", "inherits"}
FLAG = re.compile(r"(?<![\w-])(?:--[A-Za-z][\w-]*|-[A-Za-z])(?![\w-])")


class StaticSnapshot:
    def __init__(self, historical):
        self.source = historical
        self.nodes = {key: {"type": row["kind"], "label": row["name"], "identity": row["identity"]}
                      for key, row in historical.nodes.items()}
        self.edges = defaultdict(set)
        self.proofs = {}

    def site(self, owner, definition, node, kind, label):
        key = site_id(owner, definition, node, kind, label)
        line, column = position(node)
        self.nodes[key] = {"type": kind, "label": label, "identity": self.nodes[owner]["identity"],
                           "line": line, "column": column}
        return key

    def edge(self, source, relation, target, *proofs):
        self.edges[source, relation, target].update(proofs)

    def existing_proof(self, key):
        self.proofs[key] = {"commit": self.source.commit, "graph_edge": key,
                            "evidence": self.source.edges[key]["evidence"]}
        return key

    def codeql_proof(self, row):
        key = proof_id(row, self.source.commit)
        self.proofs[key] = {"commit": self.source.commit, "extractor": "CodeQL", **row}
        return key

    def add_diagnostics(self, rows, symbols):
        sites = list(diagnostic_sites(rows, symbols))
        for row, owner, definition, call, literal in sites:
            call_id = self.site(owner, definition, call, "diagnostic_site", ast.unparse(call.func))
            message = self.site(owner, definition, literal, "message", row["label"])
            proof = self.codeql_proof(row)
            self.edge(owner, "contains_diagnostic_site", call_id, proof)
            self.edge(call_id, "emits_literal", message, proof)
        for row, owner, definition, test, branch, call, _ in diagnostic_guards(rows, symbols, sites):
            condition = self.site(owner, definition, test, "condition", f"{branch} branch of ({ast.unparse(test)})")
            diagnostic = site_id(owner, definition, call, "diagnostic_site", ast.unparse(call.func))
            self.edge(condition, "controls_diagnostic_site", diagnostic, self.codeql_proof(row))

    def add_options(self, rows, symbols):
        flows = defaultdict(list)
        for record in keyword_flows(rows, symbols):
            row, owner, *_ = record
            flows[owner, row["label"]].append(record)
        for command, node in self.source.nodes.items():
            if node["kind"] != "command":
                continue
            offers = {target: key for target, key in self.source.outgoing[command, "offers_option"]}
            for option in verified_cards(self.source, command):
                binding = option["field"]["edge"]
                flag = self.source.edges[binding]["from"]
                field = option["field"]["target"]
                binding_proof = self.existing_proof(binding)
                self.edge(command, "offers_option", flag, self.existing_proof(offers[flag]), binding_proof)
                self.edge(flag, "sets", field, binding_proof)
                for owner, declaration in option["declares"].items():
                    self.edge(owner, "declares_option", flag, self.existing_proof(declaration), binding_proof)
                for owner, read_proof in option["reads"].items():
                    read_proof = self.existing_proof(read_proof)
                    self.edge(field, "directly_read_by", owner, read_proof)
                    for call, control in option["guards"].items():
                        if self.nodes[call]["identity"].partition(":")[0] == owner:
                            self.edge(owner, "contains_call_guarded_by_option", call, self.existing_proof(control))
                    for row, _, definition, read, call, argument in flows[owner, option["dest"]]:
                        proof = self.codeql_proof(row)
                        read_id = self.site(owner, definition, read, "option_read", ast.unparse(read))
                        keyword = self.site(owner, definition, argument, "keyword_argument", row["slot"])
                        call_id = self.site(owner, definition, call, "call_site", ast.unparse(call.func))
                        self.edge(field, "read_at", read_id, read_proof, proof)
                        self.edge(read_id, "flows_to_keyword", keyword, proof)
                        self.edge(keyword, "argument_of", call_id, proof)

    def build(self, rows, symbols):
        for key, edge in self.source.edges.items():
            if edge["relation"] in STRUCTURAL:
                self.edge(edge["from"], edge["relation"], edge["to"], self.existing_proof(key))
        self.add_diagnostics(rows, symbols)
        self.add_options(rows, symbols)
        edges = [{"from": a, "relation": rel, "to": b, "proofs": sorted(proofs)}
                 for (a, rel, b), proofs in sorted(self.edges.items())]
        return {"commit": self.source.commit, "nodes": self.nodes, "edges": edges, "proofs": self.proofs}


def build(repository, history, codeql_dir):
    snapshots = {}
    for commit, meta in history["snapshots"].items():
        if not meta["codeql_export"]:
            raise ValueError(f"No historical CLI CodeQL export for {commit}")
        path = codeql_dir / commit / "resolution.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        snapshot = Snapshot(history, commit)
        symbols = load_symbols(repository, snapshot, {row["path"] for row in rows})
        snapshots[commit] = {**StaticSnapshot(snapshot).build(rows, symbols), "committed_at": meta["committed_at"]}
    return {"format": "csvkit-static-kg-v1", "snapshots": snapshots}


# This schema is fixed by the static extractor, independently of later snapshots.
NODE_TYPES = ("attribute", "call", "call_site", "class", "command", "condition", "diagnostic_site",
              "file", "function", "instance_field", "keyword_argument", "message", "option", "option_read")
FORWARD_RELATIONS = ("argument_of", "contains", "contains_call_guarded_by_option", "contains_diagnostic_site",
                     "controls_diagnostic_site", "declares_option", "directly_read_by", "emits_literal",
                     "flows_to_keyword", "implemented_by", "inherits", "offers_option", "read_at", "sets")
RELATIONS = FORWARD_RELATIONS + tuple(f"reverse:{rel}" for rel in FORWARD_RELATIONS)


def checked_snapshot(graph, commit):
    if graph["format"] != "csvkit-static-kg-v1":
        raise ValueError("Expected the independently extracted static code KG")
    snapshot = graph["snapshots"][commit]
    if snapshot["commit"] != commit or any(proof.get("commit") != commit for proof in snapshot["proofs"].values()):
        raise ValueError(f"Graph or proof revision differs from {commit}")
    for edge in snapshot["edges"]:
        if ({edge["from"], edge["to"]} - snapshot["nodes"].keys()
                or not edge["proofs"] or set(edge["proofs"]) - snapshot["proofs"].keys()):
            raise ValueError(f"Graph edge has missing nodes or evidence on revision {commit}")
    return snapshot


def linked_nodes(text, nodes, options):
    """Link explicit command, option, and diagnostic mentions without answer labels."""
    names = {node.get("name", node.get("label")).lower(): key for key, node in nodes.items()
             if node.get("kind", node.get("type")) == "command"}
    commands, command_flags = set(), set()
    if names:
        names_pattern = "|".join(map(re.escape, sorted(names)))
        pattern = re.compile(r"(?<![\w/-])(?:" + names_pattern + r")(?![\w/-])", re.I)
        for segment in re.split(r"[\n|;]", text):
            matches = list(pattern.finditer(segment))
            for index, match in enumerate(matches):
                owner = names[match.group().lower()]
                commands.add(owner)
                end = matches[index + 1].start() if index + 1 < len(matches) else len(segment)
                command_flags.update((owner, flag) for flag in FLAG.findall(segment[match.end():end]))
        if len(commands) == 1:
            only, = commands
            command_flags.update((only, flag) for flag in FLAG.findall(text))
    options_by_flag = defaultdict(set)
    for owner, flag, node in options:
        if (owner, flag) in command_flags:
            options_by_flag[owner, flag].add(node)
    linked_options = {next(iter(keys)) for keys in options_by_flag.values() if len(keys) == 1}
    diagnostics = {key for key, node in nodes.items() if node.get("type") == "message"
                   and len(node["label"]) >= 12 and node["label"].lower() in text.lower()}
    files = {key for key, node in nodes.items() if node.get("type", node.get("kind")) == "file"
             and "/" in node.get("label", node.get("name"))
             and re.search(r"(?<![\w/])" + re.escape(node.get("label", node.get("name"))) + r"(?![\w/])", text)}
    return sorted(commands | linked_options | diagnostics | files)


def canonical(edge):
    source, relation, target = edge
    return (target, relation.removeprefix("reverse:"), source) if relation.startswith("reverse:") else edge


class SnapshotGraph:
    def __init__(self, snapshot, types, relations):
        self.commit = snapshot["commit"]
        self.proofs = snapshot["proofs"]
        self.nodes = snapshot["nodes"]
        self.witnesses = {(edge["from"], edge["relation"], edge["to"]): frozenset(edge["proofs"])
                          for edge in snapshot["edges"]}
        self.keys = sorted(self.nodes)
        self.index = {key: index for index, key in enumerate(self.keys)}
        options = []
        encoded = []
        for edge in sorted(self.witnesses):
            source, relation, target = edge
            encoded.append((self.index[source], self.index[target], relations[relation], edge))
            encoded.append((self.index[target], self.index[source], relations[f"reverse:{relation}"], edge))
            if relation == "offers_option":
                node = self.nodes[target]
                options.extend((source, flag, target) for flag in FLAG.findall(node.get("label", node.get("name", ""))))
        self.options = options
        self.encoded = encoded
        self.sources, self.targets, self.relations = torch.tensor([item[:3] for item in encoded],
                                                                 dtype=torch.long).reshape(-1, 3).T
        self.types = torch.tensor([types[self.nodes[key]["type"]] for key in self.keys])
        self.views = {}

    def supports(self, answer):
        """Require every labeled edge and witness on this exact revision."""
        return bool(answer) and all(
            path and all(
                edge["proofs"] and set(edge["proofs"]) <= self.witnesses.get(
                    (edge["from"], edge["relation"], edge["to"]), frozenset())
                for edge in path
            ) for path in answer
        )

    def view(self, text):
        linked = linked_nodes(text, self.nodes, self.options)
        if not linked:
            return None
        # Option and message seeds provide more specific explanations than a command root.
        seeds = tuple(sorted(linked, key=lambda key: (
            self.nodes[key].get("type", self.nodes[key].get("kind")) not in {"option", "message"}, key)))
        if seeds not in self.views:
            self.views[seeds] = View(self, seeds)
        return self.views[seeds]

class View:
    def __init__(self, snapshot, seeds):
        self.nodes = snapshot.keys
        self.index = snapshot.index
        self.types = snapshot.types
        self.sources, self.targets, self.relations = snapshot.sources, snapshot.targets, snapshot.relations
        self.raw_edges = [row[3] for row in snapshot.encoded]
        self.seed_indices = [self.index[key] for key in seeds]
        self.seed_distribution = torch.zeros(len(self.nodes))
        self.seed_distribution[self.seed_indices] = 1

    @cached_property
    def predecessor_trees(self):
        outgoing = [[] for _ in self.nodes]
        for index, (a, b) in enumerate(zip(self.sources.tolist(), self.targets.tolist())):
            outgoing[a].append((b, index))
        trees = []
        for seed in self.seed_indices:
            predecessor = {seed: None}
            queue = deque([seed])
            while queue:
                node = queue.popleft()
                for neighbor, edge in outgoing[node]:
                    if neighbor not in predecessor:
                        predecessor[neighbor] = node, edge
                        queue.append(neighbor)
            trees.append(predecessor)
        return trees

    def endpoints(self, probabilities, mass=0.95):
        scores = probabilities.tolist()
        selected = []
        cumulative = 0.0
        for endpoint in torch.argsort(probabilities, descending=True, stable=True).tolist():
            if scores[endpoint] <= 0:
                break
            selected.append(endpoint)
            cumulative += scores[endpoint]
            if cumulative >= mass:
                break
        return selected

    def paths(self, probabilities, path_budget, mass=0.95):
        paths, returned = [], set()
        for endpoint in self.endpoints(probabilities, mass):
            for tree in self.predecessor_trees:
                if endpoint not in tree or tree[endpoint] is None:
                    continue
                cursor, edges = endpoint, []
                while tree[cursor] is not None:
                    parent, edge = tree[cursor]
                    source, relation, target = self.raw_edges[edge]
                    edges.append((source, relation, target) if self.nodes[parent] == source
                                 else (target, f"reverse:{relation}", source))
                    cursor = parent
                path = tuple(reversed(edges))
                if path not in returned:
                    paths.append(path)
                    returned.add(path)
                    if len(paths) >= path_budget:
                        return paths
        return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--codeql-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    graph = build(args.repository, json.loads(args.history.read_text()), args.codeql_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {len(graph['snapshots'])} independent static KG snapshots", flush=True)
