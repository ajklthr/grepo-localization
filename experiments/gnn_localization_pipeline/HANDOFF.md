# Handoff: where the project stands

## Status

- **Pipeline:** complete and reproducible. `run_all.sh` goes from the GREPO download to the results tables.
- **Results:** every run behind our write-up is in `results/runs/`. `python evaluate.py` rebuilds all of its tables
  from these files, with no data download needed (the output is saved in `results/summary.txt`).
- **Best models, picked on validation, single models:**
  - Setting A (all gold): all@20 24.5, all@50 33.3.
  - Setting B (non-test gold): all@20 38.0, all@50 47.5.

## What we learned

1. **Pool misses dominate.** On 51% of test issues some gold function never enters the candidate pool. What helped
   was adding BM25 evidence and the history of past fixes to the pool, not a better ranker.
2. **Ranking is saturated.** The following all land within about one point of each other:
   - the encoder type (GAT, R-GCN, APPNP);
   - model size;
   - joint training on all repos;
   - the listwise loss;
   - query conditioning.

   Message passing itself still matters: an MLP is 1.3 points behind in setting A and 2.8 in setting B.
3. **Tests are a big part of the gold set** (18–40% of gold functions in the test repos). Nothing in the issue or the
   history predicts which tests a fix edits. Setting B drops them, and there the graph layers help about twice as much.

## Gap to the proposal (the main thing left to do)

The proposal's contribution is a **set-aware decoder**. It builds the answer one node at a time, conditioned on the
nodes already picked and the remaining budget, and is compared against Top-K, tuned thresholds and MMR at the same
inspection budget. **It has not been built.** all@K is the proposal's complete-set recall with a budget of K nodes.

Suggested plan:

1. **Freeze an encoder.** Retrain the setting B model, adding a dump of the node hidden states next to the scores.
   Start from `models.score` and `train.py --save-scores`.
2. **Build the decoder.** Score the next node from its GNN score and hidden state, plus features of the picked set:
   - same file or class as a picked node;
   - graph distance to the picked set;
   - the number picked so far;
   - the remaining budget.

   Add a STOP action. Supervise with "any remaining gold node is correct" (permutation-insensitive).
3. **Add the baselines** on the same candidates: Top-K, a tuned score threshold, a predicted set size, and MMR.
4. **Report all@K and recall-cost curves.** Budgets can be counted in nodes, or in code tokens from the `attr`
   column of the node table.

Upper bound to keep in mind: a decoder only reorders the pool. Only the 25% of issues whose whole gold set is
in the pool, but ranked below 20, can be fixed this way. About half of those miss exactly one function, which
usually shares a file with gold the model already found. That is the proposal's "complementary component" case.

Other open items from the proposal:
- the Hit@K numbers;
- GraphSAGE runs (the encoder is in `models.py`, use `--models sage`);
- held-out-repo evaluation (train on three repos, test on the fourth).

## Practical notes

- **Data:** `python data.py --download --embeddings` fetches about 40 GB from ModelScope into `data/raw`. Graph caches
  go to `data/prepared` (several GB). Both are git-ignored. To use another location, set `GREPO_RAW` and
  `GREPO_PREPARED`.
- **Compute:** pool building and the graph layers run on CPU; training needs a GPU to be practical.
- **Run naming:** `results/runs/<tag>__<model>.csv`, where the tag is `joint_` or `perrepo_` plus the graph variant.
  `_list` marks the listwise loss, `_h128` a hidden size of 128, and `_nt` setting B.
  - Each row is one issue, split and seed, holding the worst gold rank for all gold and for non-test gold.
  - all@K is `worst_rank <= K`.
  - The per-repo runs from before validation tracking have only test rows, so model selection ignores them.
- **Leakage rules** are listed in the README and at the top of `data.py`. Keep them when adding features:
  - nothing from after the issue time;
  - no `endtimestamp`;
  - no PR patches or issue comments.
- **Not included:**
  - saved candidate scores (570 MB; regenerate them with `train.py --save-scores`);
  - dead-end experiments: dense retrieval, co-change features, C&S smoothing, the complete-set surrogate loss and
    score ensembles. All of them were measured and gave no gain.
