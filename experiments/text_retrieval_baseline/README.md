# Text retrieval baseline for code localization

## Setup

Rank the original bug report against all code-bearing nodes live at the recorded GREPO issue time. The csvkit run covers **68 issues**, **250–626 candidates per issue**, and **541 changed-node labels**, all present in the candidate sets.

The 17 configurations compare word and code-aware BM25, Qwen cosine, reciprocal rank fusion (RRF, constant 60), and min–max fusion at 25%, 50%, and 75% semantic weight. MiniLM reranks the same top 20 from equal-weight code-aware RRF, either by its own scores or by blending ranks. Gold labels are used for scoring. Hit@K counts issues with any gold in the top K. Recall@10 averages the share of each issue's gold retrieved. MRR tracks the rank of the first gold.

## Results

| Configuration | MRR, all 68 | Hit@1 | Hit@5 | Hit@20 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word BM25 | 0.180 | 4/68 | 20/68 | 45/68 | 15.0% |
| Code-aware BM25 | 0.167 | 3/68 | 20/68 | 46/68 | 19.3% |
| Qwen cosine | 0.366 | 16/68 | 35/68 | 55/68 | 37.1% |
| Equal-weight code-aware RRF | 0.303 | 11/68 | 32/68 | 54/68 | 33.0% |
| Equal-weight RRF + MiniLM, pure order | 0.308 | 12/68 | 26/68 | 54/68 | 34.6% |
| Equal-weight RRF + MiniLM, blended order | 0.337 | 13/68 | 37/68 | 54/68 | 36.1% |
| Code-aware RRF, 75% semantic | 0.345 | 13/68 | 39/68 | 55/68 | 38.6% |
| Word RRF, 75% semantic | 0.325 | 10/68 | 39/68 | 56/68 | 38.7% |

**Qwen cosine** had the highest MRR across all 68 issues. **Word RRF at 75% semantic weight** found gold in the top 20 for the most issues. **MiniLM blending** moved the first gold up on 29 reports and down on 14 versus the equal-weight hybrid. MiniLM was the only cross-encoder tested. [Full metrics for all 17 configurations](results/metrics.csv) · [Per-issue rankings](results/cases.jsonl)

## Reproduce

Use the cached original reports and Qwen vectors. The MiniLM run used float64 because the local float32 runtime produced nonfinite scores. Use the trusted graph flag only with trusted GREPO files.

```sh
export PYTHONPATH=src:experiments:grepo_workspace/runtime/qwen3
.venv/bin/python -m text_retrieval_baseline.run \
  --repo csvkit \
  --issues grepo_workspace/issue_vectors/manifest.json \
  --report-cache grepo_workspace/issue_vectors \
  --query-vectors grepo_workspace/bug_report_embeddings.safetensors \
  --trust-grepo-graph \
  --reranker minilm=grepo_workspace/model_cache/ms-marco-minilm-l6-v2-233902d \
  --reranker-dtype float64 \
  --output experiments/text_retrieval_baseline/results
```

## Run on any Git repository

Use a local checkout or bare repository containing the historical commits, a Python environment with `torch`, `safetensors`, and `transformers`, and a local embedding checkpoint. A local scalar cross-encoder enables the reranking comparison.

Create `issues.jsonl` with one row per issue. Set `snapshot` to the commit immediately before the report, `report` to the original title and body, and `gold` to repository-relative changed-file paths. Use `test` for evaluation and `dev` for any issues you want to use for configuration selection.

```json
{"repo":"example","issue":42,"snapshot":"<pre-report-commit>","report":"CSV import fails on quoted headers\nOriginal report body here","gold":["src/importer.py"],"split":"test"}
```

```sh
PYTHONPATH=grepo_workspace/runtime/qwen3 .venv/bin/python experiments/text_retrieval_baseline/run_repo.py \
  --git /path/to/repo --reports issues.jsonl \
  --encoder /path/to/dense-checkpoint \
  --reranker model=/path/to/cross-encoder \
  --output /path/to/results \
  -- --pooling last --shortlist 20
```

The script exports UTF-8 file candidates to `results/snapshots/` and writes `metrics.csv`, `summary.json`, and `cases.jsonl` to the output directory. Repeat `--extension` to restrict candidates by file type, or omit it to consider all eligible text files. Options after `--` go to the evaluator, including `--query-prefix`, `--max-length`, and `--reranker-dtype float64`.

For method-level evaluation, use `python -m text_retrieval_baseline.run --manifest …` with `experiments` on `PYTHONPATH`. Add a `nodes` field pointing to the candidate JSON array and use matching method IDs in `gold`. Each candidate has an `id` and optional `path`, `name`, and `code`. Supply `--encoder` or a `vectors` safetensors file with `query` and `documents` in candidate order.
