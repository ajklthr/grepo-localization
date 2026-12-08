"""Export file candidates from named historical revisions without a checkout."""

import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def snapshot_files(repo, revision, extensions, max_bytes):
    archive = git(repo, "archive", "--format=tar", revision)
    result = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as contents:
        for entry in contents:
            path = Path(entry.name)
            if not entry.isfile() or entry.size > max_bytes or (extensions and path.suffix not in extensions):
                continue
            data = contents.extractfile(entry).read()
            if b"\0" in data:
                continue
            try:
                code = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if code.strip():
                result.append(dict(id=path.as_posix(), path=path.as_posix(), code=code))
    return sorted(result, key=lambda row: row["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path, help="JSONL with repo, issue, snapshot, report, gold and split")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extension", action="append", default=[], help="Optional extension including its leading dot")
    parser.add_argument("--max-bytes", type=int, default=262144)
    args = parser.parse_args()
    if args.max_bytes < 1:
        parser.error("--max-bytes must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    manifests = []
    seen = set()
    with args.reports.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            revision = git(args.git, "rev-parse", "--verify", "--end-of-options",
                           row["snapshot"] + "^{commit}").decode().strip()
            name = f"{revision}.nodes.json"
            if revision not in seen:
                nodes = snapshot_files(args.git, revision, set(args.extension), args.max_bytes)
                (args.output / name).write_text(json.dumps(nodes, ensure_ascii=False) + "\n", encoding="utf-8")
                seen.add(revision)
            manifests.append({**row, "snapshot": revision, "nodes": name})
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in manifests:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
