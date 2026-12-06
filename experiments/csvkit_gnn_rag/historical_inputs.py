"""Project historical graph data and join CodeQL rows to exact-revision Python source."""

import ast
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import subprocess
import tarfile
import tokenize


def identifier(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


class Definitions(ast.NodeVisitor):
    """Index definitions by their Python qualified names."""

    def __init__(self):
        self.definitions = {}
        self.scope = []

    def definition(self, node):
        self.scope.append(node.name)
        self.definitions[".".join(self.scope)] = node
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = definition


def local_nodes(definition):
    """Walk one definition and exclude nested definitions."""
    pending = list(reversed(definition.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def option_read(node):
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and ast.unparse(node.value) == "self.args":
        return node.attr
    if (isinstance(node, ast.Call) and ast.unparse(node.func) == "getattr" and len(node.args) >= 2
            and ast.unparse(node.args[0]) == "self.args" and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)):
        return node.args[1].value
    return None


def python_files(repo, commit):
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", commit])
    with tarfile.open(fileobj=BytesIO(archive)) as members:
        for member in members:
            if member.isfile() and member.name.endswith(".py"):
                with members.extractfile(member) as handle:
                    yield member.name, handle.read()


class Snapshot:
    def __init__(self, graph, commit):
        if commit not in graph["snapshots"]:
            raise ValueError(f"Unknown historical snapshot {commit}")
        self.commit = commit
        self.nodes = {key: {name: value for name, value in node.items() if name != "commits"}
                      for key, node in graph["nodes"].items() if commit in node["commits"]}
        self.edges = {key: {"from": edge["from"], "to": edge["to"], "relation": edge["relation"],
                            "evidence": edge["at"][commit]}
                      for key, edge in graph["edges"].items() if commit in edge["at"]}
        self.outgoing, self.incoming = defaultdict(list), defaultdict(list)
        for key, edge in self.edges.items():
            if edge["from"] not in self.nodes or edge["to"] not in self.nodes:
                raise ValueError(f"Inactive endpoint on edge {key}")
            self.outgoing[edge["from"], edge["relation"]].append((edge["to"], key))
            self.incoming[edge["to"], edge["relation"]].append((edge["from"], key))

    def option_bindings(self, command, flag):
        for command_id, node in self.nodes.items():
            if node["kind"] != "command" or node["name"] != command:
                continue
            for option, _ in self.outgoing[command_id, "offers_option"]:
                if flag in self.nodes[option]["flags"]:
                    yield from self.outgoing[option, "stores_as"]


def matching_proof(snapshot, edge, kind, value=None):
    row = snapshot.edges[edge]
    return [proof for proof in row["evidence"] if proof["extractor"] == "CodeQL"
            and proof.get("fact_kind") == kind and (value is None or proof["fact_value"] == value)]


def exact_sites(proofs):
    return {(proof["path"], proof["source_scope"], proof["source_line"], proof["source_column"])
            for proof in proofs}


def verified_cards(snapshot, command_id):
    """Find parser bindings, readers, and guards corroborated by CodeQL."""
    command = snapshot.nodes[command_id]["name"]
    cards = []
    for option, _ in snapshot.outgoing[command_id, "offers_option"]:
        for flag in snapshot.nodes[option]["flags"]:
            bindings = list(snapshot.option_bindings(command, flag))
            if len(bindings) != 1:
                continue
            (field, store), = bindings
            dest = snapshot.nodes[field]["name"]
            flag_sites = exact_sites(matching_proof(snapshot, store, "has_positional_flag_argument", flag))
            dest_sites = exact_sites(matching_proof(snapshot, store, "has_dest_keyword_value", dest))
            declarations = {}
            for owner, edge in snapshot.incoming[option, "declares_option"]:
                owner_node = snapshot.nodes[owner]
                ast_sites = {(proof["path"], owner_node["name"], proof["line"], proof["column"])
                             for proof in snapshot.edges[edge]["evidence"] if proof["extractor"] == "python_ast"}
                if ast_sites & flag_sites & dest_sites:
                    declarations[owner] = edge
            if len(declarations) != 1:
                continue
            readers = {reader: edge for reader, edge in snapshot.incoming[field, "reads_option"]
                       if matching_proof(snapshot, edge, "method_contains_option_attribute", dest)}
            guards = {call: edge for call, edge in snapshot.outgoing[field, "appears_in_if_guard_for_call"]
                      if matching_proof(snapshot, edge, "condition_controls_call")}
            cards.append({"flag": flag, "dest": dest, "field": {"target": field, "edge": store},
                          "declares": declarations, "reads": readers, "guards": guards})
    return sorted(cards, key=lambda row: row["flag"])


def position(node):
    return node.lineno, node.col_offset + 1


def get_site(nodes, row, role, kind):
    key = int(row[f"{role}_line"]), int(row[f"{role}_column"])
    return next((node for node in nodes[key] if isinstance(node, kind)), None)


def load_symbols(repo, snapshot, paths):
    result = {}
    by_path = defaultdict(dict)
    for key, node in snapshot.nodes.items():
        if node["kind"] == "function":
            by_path[node["path"]][node["name"]] = key
    for path, contents in python_files(repo, snapshot.commit):
        if path not in paths or path not in by_path:
            continue
        encoding, _ = tokenize.detect_encoding(BytesIO(contents).readline)
        source = contents.decode(encoding)
        index = Definitions()
        index.visit(ast.parse(source))
        for scope, definition in index.definitions.items():
            key = by_path[path].get(scope)
            if key is None:
                continue
            nodes = defaultdict(list)
            for node in local_nodes(definition):
                if hasattr(node, "lineno"):
                    nodes[position(node)].append(node)
            result[path, scope] = key, definition, nodes
    return result


def proof_id(row, commit):
    return identifier(commit, sorted(row.items()))


def site_id(owner, definition, node, kind, label):
    line, column = position(node)
    return identifier(owner, kind, label, line - definition.lineno, column)


def diagnostic_sites(rows, symbols):
    """Match literal diagnostic calls to both their AST expressions and CodeQL sites."""
    for row in rows:
        if row["relation"] != "emits_literal_diagnostic":
            continue
        match = symbols.get((row["path"], row["scope"]))
        if match is None:
            continue
        owner, definition, nodes = match
        call = get_site(nodes, row, "source", ast.Call)
        literal = get_site(nodes, row, "target", ast.Constant)
        if not call or not literal or not call.args or call.args[0] is not literal or literal.value != row["label"]:
            continue
        name = ast.unparse(call.func)
        raises = any(isinstance(node, ast.Raise) and node.exc is call for values in nodes.values()
                     for node in values)
        if raises or name == "self.argparser.error":
            yield row, owner, definition, call, literal


def diagnostic_guards(rows, symbols, sites):
    """Select directly enclosing branches whose diagnostic control is verified by CodeQL."""
    calls = {(row["path"], row["scope"], position(call), row["label"]): (call, literal)
             for row, _, _, call, literal in sites}
    for row in rows:
        if row["relation"] != "guards_diagnostic":
            continue
        target = int(row["target_line"]), int(row["target_column"])
        decoded = calls.get((row["path"], row["scope"], target, row["label"]))
        if decoded is None:
            continue
        call, literal = decoded
        owner, definition, nodes = symbols[row["path"], row["scope"]]
        condition = get_site(nodes, row, "source", ast.expr)
        detail = get_site(nodes, row, "detail", ast.expr)
        if condition is None or detail is None or detail not in ast.walk(condition):
            continue
        branches = [node for values in nodes.values() for node in values
                    if isinstance(node, ast.If) and node.test is condition]
        names = {name for branch in branches for name, statements in (("if", branch.body), ("else", branch.orelse))
                 if any((isinstance(statement, ast.Expr) and statement.value is call)
                        or (isinstance(statement, ast.Raise) and statement.exc is call) for statement in statements)}
        if len(names) == 1:
            yield row, owner, definition, condition, next(iter(names)), call, literal


def keyword_flows(rows, symbols):
    """Match local CodeQL value flow to an AST option read, keyword, and call."""
    for row in rows:
        if row["relation"] != "option_flows_to_keyword":
            continue
        match = symbols.get((row["path"], row["scope"]))
        if match is None:
            continue
        owner, definition, nodes = match
        read = get_site(nodes, row, "source", ast.expr)
        call = get_site(nodes, row, "target", ast.Call)
        argument = get_site(nodes, row, "detail", ast.expr)
        if read is None or call is None or argument is None or option_read(read) != row["label"]:
            continue
        if any(kw.arg == row["slot"] and kw.value is argument for kw in call.keywords):
            yield row, owner, definition, read, call, argument
