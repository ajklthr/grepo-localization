#!/usr/bin/env python3
"""Run the file-level text retrieval baseline on a local Git repository."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--git", type=Path, required=True, help="Local checkout or bare Git repository")
    parser.add_argument("--reports", type=Path, required=True, help="JSONL of reports, pre-report commits, and gold paths")
    parser.add_argument("--encoder", type=Path, required=True, help="Local dense embedding checkpoint")
    parser.add_argument("--reranker", action="append", default=[], metavar="NAME=MODEL_DIR")
    parser.add_argument("--output", type=Path, required=True, help="Directory for snapshots, rankings, and metrics")
    parser.add_argument("--extension", action="append", default=[], help="Optional file extension such as .py")
    parser.add_argument("--max-bytes", type=int, default=262144, help="Maximum size of an indexed text file")
    parser.add_argument("retrieval_args", nargs=argparse.REMAINDER,
                        help="Extra retrieval options after --, such as --pooling mean or --shortlist 40")
    args = parser.parse_args()
    extra = args.retrieval_args
    if extra:
        if extra[0] != "--":
            parser.error("Put extra retrieval options after --")
        extra = extra[1:]

    experiment = Path(__file__).resolve().parent
    snapshots = args.output / "snapshots"
    export = [sys.executable, str(experiment / "prepare_git.py"), "--git", str(args.git), "--reports", str(args.reports),
              "--output", str(snapshots), "--max-bytes", str(args.max_bytes)]
    for extension in args.extension:
        export.extend(("--extension", extension))
    subprocess.run(export, check=True)

    environment = os.environ.copy()
    inherited = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(experiment.parent), inherited)))
    evaluate = [sys.executable, "-m", "text_retrieval_baseline.run", "--manifest", str(snapshots / "manifest.jsonl"),
                "--encoder", str(args.encoder), "--output", str(args.output)]
    for reranker in args.reranker:
        evaluate.extend(("--reranker", reranker))
    subprocess.run([*evaluate, *extra], env=environment, check=True)


if __name__ == "__main__":
    main()
