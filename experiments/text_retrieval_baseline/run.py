"""Evaluate lexical, dense, hybrid, and reranked source retrieval."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import json
from pathlib import Path
import re

import torch
from torch.nn.functional import normalize

from .inputs import generic_cases, grepo_cases, read_json, text


WORD = re.compile(r"[\w]+")
CODE = re.compile(r"(?<![\w-])(?:--[\w][\w-]*|-[A-Za-z])(?![\w-])|[\w]+(?:[./:-][\w]+)*")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
DEFAULT = "code/rrf/0.5"
WEIGHTS = (0.25, 0.5, 0.75)
CUTOFFS = (1, 5, 10, 20)


def words(value, tokenizer):
    if tokenizer == "word":
        return WORD.findall(value.casefold())
    output = []
    for token in CODE.findall(value):
        parts = re.findall(r"[^\W_]+", CAMEL.sub(" ", token))
        whole = token if token.startswith("-") else token.casefold()
        output.extend(dict.fromkeys([whole, *(part.casefold() for part in parts)]))
    return output


@lru_cache(maxsize=65536)
def counts(document, tokenizer):
    return Counter(words(document, tokenizer))


def bm25(documents, report, tokenizer):
    terms = list(dict.fromkeys(words(report, tokenizer)))
    docs = [counts(document, tokenizer) for document in documents]
    lengths = torch.tensor([sum(doc.values()) for doc in docs], dtype=torch.float64)
    frequencies = torch.tensor([[doc[term] for term in terms] for doc in docs], dtype=torch.float64)
    df = (frequencies > 0).sum(dim=0)
    idf = torch.log1p((len(docs) - df + 0.5) / (df + 0.5))
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean().clamp_min(1))
    return (idf * (frequencies * 2.2) / (frequencies + norm[:, None])).sum(dim=1)


def order(scores):
    return torch.argsort(scores, descending=True, stable=True)


def normalize_scores(scores, mode):
    if mode == "minmax":
        return (scores - scores.min()) / (scores.max() - scores.min()).clamp_min(1e-12)
    ranked = order(scores)
    ranks = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    ranked_scores = scores[ranked]
    new_group = torch.cat((torch.tensor([True]), ranked_scores[1:] != ranked_scores[:-1]))
    ranks = torch.cummax(torch.where(new_group, ranks, 0), dim=0).values
    return torch.empty_like(ranks).scatter_(0, ranked, 1 / (60 + ranks))


class LocalModel:
    def __init__(self, path, batch, max_length, *, rerank=False, pooling="last", prefix="", dtype=torch.float32):
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification if rerank else AutoModel
        self.model = model.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                          use_safetensors=True).to(dtype=dtype).eval()
        self.batch, self.max_length, self.pooling, self.prefix = batch, max_length, pooling, prefix

    @torch.inference_mode()
    def encode(self, documents, query=False):
        values = []
        for offset in range(0, len(documents), self.batch):
            batch = documents[offset:offset + self.batch]
            if query:
                batch = [self.prefix + item for item in batch]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                    max_length=self.max_length)
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"]
            if self.pooling == "mean":
                values.append((hidden * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True))
            else:
                last = (mask * torch.arange(mask.shape[1])).amax(dim=1)
                values.append(hidden[torch.arange(len(batch)), last])
        return torch.cat(values).float()

    @torch.inference_mode()
    def rerank(self, report, documents):
        scores = []
        for offset in range(0, len(documents), self.batch):
            batch = documents[offset:offset + self.batch]
            pairs = self.tokenizer([report] * len(batch), batch, truncation="longest_first", padding=True,
                                   max_length=self.max_length, return_tensors="pt")
            values = self.model(**pairs).logits
            if values.shape != (len(batch), 1) or not torch.isfinite(values).all():
                raise ValueError("Reranker must return a finite scalar for each pair")
            scores.append(values[:, 0])
        return torch.cat(scores)


def record(ranking, gold, ids):
    ranked = [ids[index] for index in ranking.tolist()]
    ranks = {key: pos for pos, key in enumerate(ranked, 1) if key in gold}
    first = min(ranks.values(), default=None)
    return {"mrr": 1 / first if first else 0, **{
        metric: value for k in CUTOFFS
        for metric, value in ((f"hit@{k}", int(first is not None and first <= k)),
                              (f"recall@{k}", sum(rank <= k for rank in ranks.values()) / len(gold)))},
        "gold_ranks": {key: ranks.get(key) for key in sorted(gold)}, "top20": ranked[:20]}


def evaluate(row, nodes, query, vectors, rerankers, shortlist):
    if (not nodes or query.ndim != 1 or vectors.shape != (len(nodes), query.numel())
            or not torch.isfinite(query).all() or not torch.isfinite(vectors).all()):
        raise ValueError(f"Invalid vectors or empty corpus for {row['issue']}")
    gold = set(map(str, row["gold"]))
    if not gold:
        raise ValueError(f"Missing gold for {row['issue']}")
    ids = [str(node["id"]) for node in nodes]
    docs = [text(node) for node in nodes]
    semantic = normalize(vectors.float()) @ normalize(query.float(), dim=0)
    results = {"semantic": record(order(semantic), gold, ids)}
    for tokenizer in ("word", "code"):
        lexical = bm25(docs, row["report"], tokenizer)
        results[f"{tokenizer}/bm25"] = record(order(lexical), gold, ids)
        for mode in ("rrf", "minmax"):
            dense = normalize_scores(semantic, mode)
            sparse = normalize_scores(lexical, mode).masked_fill(lexical == 0, 0)
            for weight in WEIGHTS:
                name = f"{tokenizer}/{mode}/{weight}"
                ranking = order(weight * dense + (1 - weight) * sparse)
                results[name] = record(ranking, gold, ids)
                if name != DEFAULT:
                    continue
                head, tail = ranking[:shortlist], ranking[shortlist:]
                for label, model in rerankers.items():
                    scores = model.rerank(row["report"], [docs[index] for index in head.tolist()])
                    pure = order(scores)
                    base = 1 / (60 + torch.arange(1, len(head) + 1, dtype=torch.float64))
                    merged = order(base + normalize_scores(scores, "rrf"))
                    for suffix, permutation in (("pure", pure), ("blend", merged)):
                        results[f"{name}/{label}/{suffix}"] = record(torch.cat((head[permutation], tail)), gold, ids)
    return {key: row[key] for key in ("repo", "issue", "snapshot", "split")} | {
        "candidates": len(nodes), "gold": len(gold), "live_code_gold": len(gold.intersection(ids)), "runs": results}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        repo, split = row["repo"], row["split"]
        for group in dict.fromkeys(("all", split, f"{repo}/all", f"{repo}/{split}")):
            groups[group].append(row)
    return {group: {mode: {"issues": len(cases), **{
        metric: sum(row["runs"][mode][metric] for row in cases) / len(cases)
        for metric in cases[0]["runs"][mode] if metric not in {"top20", "gold_ranks"}}}
        for mode in cases[0]["runs"]} for group, cases in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--repo", help="GREPO repo with local release artifacts")
    parser.add_argument("--workspace", type=Path, default=Path("grepo_workspace"))
    parser.add_argument("--issues", type=Path, help="JSON list or object with issue_ids for cached GREPO cohort")
    parser.add_argument("--report-cache", type=Path, help="Original report records stored next to cached query vectors")
    parser.add_argument("--query-vectors", type=Path)
    parser.add_argument("--trust-grepo-graph", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--encoder-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--pooling", choices=("last", "mean"), default="last")
    parser.add_argument("--reranker", action="append", default=[], metavar="NAME=MODEL_DIR")
    parser.add_argument("--reranker-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shortlist", type=int, default=20)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if min(args.shortlist, args.batch, args.max_length, args.threads) < 1:
        parser.error("Budgets and thread counts must be positive")
    torch.set_num_threads(args.threads)
    models = {}
    for item in args.reranker:
        label, sep, path = item.partition("=")
        if not sep or not label or not path or label in models:
            parser.error("Use distinct --reranker NAME=MODEL_DIR entries")
        models[label] = LocalModel(path, args.batch, args.max_length, rerank=True,
                                   dtype=getattr(torch, args.reranker_dtype))
    if args.repo:
        if not (args.issues and args.query_vectors and args.trust_grepo_graph):
            parser.error("GREPO requires --issues, --query-vectors, and --trust-grepo-graph")
        ids = read_json(args.issues)
        cases = grepo_cases(args.workspace, args.repo, ids["issue_ids"] if isinstance(ids, dict) else ids,
                            args.query_vectors, args.report_cache)
    else:
        encoder = (LocalModel(args.encoder, args.batch, args.max_length,
                              pooling=args.pooling, prefix=args.query_prefix,
                              dtype=getattr(torch, args.encoder_dtype)) if args.encoder else None)
        cases = generic_cases(args.manifest, encoder)
    rows = []
    for row, nodes, query, vectors in cases:
        rows.append(evaluate(row, nodes, query, vectors, models, args.shortlist))
        if len(rows) % 10 == 0:
            print(f"Scored {len(rows)} issues.", flush=True)
    if not rows:
        parser.error("No evaluation issues")
    metrics = summarize(rows)
    chosen = max(metrics["dev"], key=lambda mode: metrics["dev"][mode]["mrr"]) if "dev" in metrics else None
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"shortlist": args.shortlist, "max_length": args.max_length, "rerankers": args.reranker,
              "reranker_dtype": args.reranker_dtype,
              "repo": args.repo, "default_configuration": DEFAULT, "selected_on_dev": chosen, "groups": metrics}
    (args.output / "summary.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with (args.output / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["split", "configuration", "issues", "mrr", *(f"{m}@{k}" for k in CUTOFFS for m in ("hit", "recall"))]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for group, modes in metrics.items():
            for mode, values in modes.items():
                writer.writerow({"split": group, "configuration": mode, **values})
    print(f"Saved {len(rows)} issues and {len(rows[0]['runs'])} configurations.", flush=True)


if __name__ == "__main__":
    main()
