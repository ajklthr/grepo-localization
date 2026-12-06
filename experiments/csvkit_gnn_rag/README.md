# csvkit GNN-RAG with fixed linking and 290 training questions

This experiment reproduces **0.931 evidence-node MRR and 78.0% complete-proof recall** on factual retrieval. Fixed linking recognizes file nodes whose category is stored in `type`. The training set retains the 290 questions that were already eligible before that fix.

## Files and data contract

| File | Responsibility |
| --- | --- |
| `code_kg.py` | Builds revision-specific graphs from historical source, structural relations, and CodeQL exports. Also exposes seed linking, snapshot loading, and shortest-path extraction. |
| `historical_inputs.py` | Projects a historical graph onto one revision and matches CodeQL evidence to Python source locations. |
| `node_model.py` | Scores nodes with relation messages conditioned on the query. |
| `train_eval.py` | Validates the frozen inputs, trains three seeds, evaluates each selected model, and checks every reported metric against the reference. |
| `data/train.jsonl`, `data/validation.jsonl`, `data/test.jsonl` | Ordered splits with 290, 299, and 866 questions across 3, 2, and 4 disjoint chronological revisions, respectively. |
| `data/vectors.safetensors` | Frozen token and relation vectors from `sentence-transformers/all-MiniLM-L6-v2` for this run. |
| `data/manifest.json` | Split revisions, input hashes, run settings, and per-seed reference metrics. |
| `results.json` | Metrics produced by the verified rerun. |

Each JSONL row has an `id`, exact Git `commit`, factual `query`, question `kind`, and one or more verified `answers`. Each answer is a bundle of paths, with each edge recording its source, relation, target, and static witnesses. The trainer checks that every labeled edge and witness is present on that question's exact revision. The graph builder takes only static inputs and can run before the questions exist.

The linker uses command names, command-scoped flags, diagnostics, and file paths from the query. The GNN scores the full graph for that revision. It learns three attention pools over the query tokens and uses them to condition relation messages in two passes. The retriever selects endpoints up to 0.95 cumulative probability and returns up to five unique shortest paths from the seeds. Evidence-node MRR measures the reciprocal rank of the first verified endpoint. Complete-proof recall measures whether the union of those paths contains every edge of at least one verified answer.

## Reproduce

Run from the repository root. The verified run used Python 3.13.0, PyTorch 2.15.0, and safetensors 0.8.0. It uses one CPU thread, four training epochs per seed, and selects each seed's checkpoint by validation MRR.

The local workspace keeps the exact graph-building inputs in `grepo_workspace/csvkit_gnn_rag_290`. They are a csvkit Git mirror, the frozen historical graph, and the ten CodeQL `resolution.csv` exports. The graph build uses those inputs independently of the training and test questions.

```sh
export PYTHONDONTWRITEBYTECODE=1

exp=experiments/csvkit_gnn_rag
run_dir=grepo_workspace/csvkit_gnn_rag_290

.venv/bin/python "$exp/code_kg.py" \
  --repository "$run_dir/csvkit.git" --history "$run_dir/graph_inputs/history.json" \
  --codeql-dir "$run_dir/graph_inputs/codeql" --output "$run_dir/static_code_kg.json"
.venv/bin/python "$exp/train_eval.py"
```

If the graph has already been built, run only the second command. The runner verifies the hash of the graph, vectors, and splits before training and exits with an error if any per-seed metric differs from the saved reference.
