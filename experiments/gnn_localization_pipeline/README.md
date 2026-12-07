# Query-conditioned GNNs for issue localization on GREPO

CS224W project. Given a GitHub issue, rank the classes and functions of the repository so that **every** function
the fix changes is near the top. We use the [GREPO](https://modelscope.cn/datasets/qingpingmomo/Grepo) benchmark
(code graphs with version history, issue rewrites and released embeddings) on four Python repos: csvkit,
streamlink, dvc and pylint.

**Metric.** all@K = 1 if the complete gold set is in the top K. We report all@20 and all@50 on the pooled test
issues of streamlink, dvc and pylint (630 issues; csvkit has only 13 test issues and is used for training only).
Splits are chronological per repo (64/16/20). Every number is the mean over 3 training seeds. Differences are paired by issue
with 95% bootstrap CIs. The final model in each setting is the single model with the best **validation** score.
No ensembles.

## Results

| Setting | Model (picked on validation) | all@20 | all@50 | BM25 alone (20 / 50) |
|---|---|---|---|---|
| A: all gold | R-GCN on PPR pool + past-issue + walk layers + test edges | 24.5 | 33.3 | 21.0 / 27.3 |
| B: non-test gold | Query-conditioned GAT with FiLM on PPR pool + past-issue + walk layers | 38.0 | 47.5 | 29.4 / 35.4 |

The full tables (each change and its paired difference, what was tried and dropped, per-repo numbers) come from
`python evaluate.py` (saved in `results/summary.txt`). Status, open work and the gap to the proposal are in
[HANDOFF.md](HANDOFF.md).

## Pipeline

| Step | Script | Graph variant written |
|---|---|---|
| Download GREPO, 1-hop anchor pools | `data.py --download --embeddings`, `data.py --onehop` | `onehop` |
| BM25 over all code alive at issue time | `bm25.py` | (top-1000 lists) |
| Hybrid pool: 1-hop + BM25 top-100, BM25 features | `hybrid_pool.py` | `hybrid` |
| PPR pool from anchors + BM25 seeds, distance labels | `ppr_pool.py`, `ppr_pool.py --cf` | `ppr`, `pprcf` |
| Past-issue layer (issues fixed earlier, typed edges) | `past_issues.py` | `*_past` |
| Evidence-walk layer (Pixie-style random walk) | `evidence_walk.py` | `*_walk` |
| Test-to-source edges | `test_links.py` | `*_tests` |
| Code and issue embeddings for the query-conditioned encoder | `query_embeddings.py` | `*_qc` |
| Non-test gold labels (setting B) | `nontest_labels.py` | `*_nt` |
| Train (GAT, R-GCN, APPNP, MLP, query-conditioned) | `train.py` | `results/runs/*.csv` |
| Tables | `evaluate.py` | stdout |
| Failure analysis | `failures.py` | stdout |
| Set decoder with STOP vs Top-K and greedy (on saved encoder scores) | `decoder.py` | `results/decoder/` |

`run_all.sh` runs everything in order. `models.py` holds the encoders, the losses, the training loop and the metric.
`data.py` holds the loading, the chronological split and the per-issue graph construction.

```bash
pip install -r requirements.txt
bash run_all.sh                 # or run the steps one by one
python evaluate.py              # works on the included results/runs without the data
```

Data goes to `data/raw` and `data/prepared` by default (set `GREPO_RAW`, `GREPO_PREPARED`, `GREPO_RESULTS` to
change this). The raw download is about 40 GB with the embeddings.

## Leakage rules

Everything a model sees must exist when the issue is opened:

- Nodes and edges are used only if they are alive at the issue's time.
- `endtimestamp` is never used as a feature, because gold nodes are replaced right after the fix.
- PR patches, issue comments and `tarfiles_ids` are never used, because they contain the fix.
- Past issues are used only if their fix landed before the current issue.
- The embedding PCA is fitted on training issues only.
