# Handoff: where the project stands

## Status

- **Pipeline:** complete and reproducible. `run_all.sh` goes from the GREPO download to the results tables.
- **Results:** every run behind our write-up is in `results/runs/`. `python evaluate.py` rebuilds all of its tables
  from these files, with no data download needed (the output is saved in `results/summary.txt`).
- **Best models, picked on validation, single models:**
  - Setting A (all gold): all@20 24.5, all@50 33.3 (Hit@20 62.5, recall@20 39.5).
  - Setting B (non-test gold): all@20 38.0, all@50 47.5 (Hit@20 68.7, recall@20 51.9).
- **Set decoder:** tried in three forms. None beats Top-K (see below).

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

## Set decoder (the proposal's method): tried, no gain

The proposal's contribution is a **set-aware decoder**. It builds the answer one node at a time, conditioned on the
nodes already picked and the remaining budget, with a STOP action, and is compared against Top-K and tuned
thresholds at the same inspection budget. all@K is the proposal's complete-set recall with a budget of K nodes.
All three versions below re-rank a frozen encoder's candidates.

1. **Selection rules** (early, on the 1-hop pool with GAT; the scripts were not carried over): a tuned score
   threshold, a predicted set size and MMR. All within about one point of Top-K.
2. **Greedy co-change decoder** (early, 1-hop pool): next node = score + beta * max relation to the picked set.
   Within one point of Top-K.
3. **Learned decoder** (`decoder.py`, on the final encoder of each setting). For each candidate in the top 150:
   - logit = scale * encoder score + MLP(static features, max/mean relation to the picked set, budget used and left);
   - relations: same file, same class, 1 and 2 hops in the code graph, co-fixed by a similar past issue or a walk
     issue, embedding cosine;
   - a STOP head;
   - loss: -log p(any gold not yet picked), or STOP once none is left, on sampled rollouts with budgets of 5–50.

   Trained on the validation issues (the encoder did not train on them), with the epoch count picked by 5-fold
   cross-validation inside them, and evaluated once on test. The greedy baseline (version 2) is re-tuned on the same
   validation issues.

Test all@K, 3 seeds, difference vs Top-K [95% CI]:

| Setting | K | Top-K | Greedy | Learned |
|---|---|---|---|---|
| A | 5 | 13.6 | +0.0 [−0.4, +0.4] | −0.3 [−0.7, +0.1] |
| A | 10 | 19.9 | −0.2 [−0.7, +0.3] | −0.3 [−0.7, +0.1] |
| A | 20 | 24.5 | +0.5 [+0.0, +1.1] | −0.4 [−0.8, +0.1] |
| A | 50 | 33.3 | −0.1 [−0.6, +0.4] | −0.1 [−0.5, +0.4] |
| B | 5 | 23.5 | −0.2 [−1.0, +0.6] | +0.2 [−0.6, +1.0] |
| B | 10 | 31.3 | −0.4 [−1.3, +0.4] | +0.4 [−0.6, +1.4] |
| B | 20 | 38.0 | +0.1 [−0.6, +0.9] | +0.0 [−1.0, +1.0] |
| B | 50 | 47.5 | −0.4 [−1.1, +0.3] | +1.1 [−0.1, +2.4] |

With STOP (at most 50 nodes) it does worse than a fixed K of the same average size:
- setting A: it almost never stops (49.6 nodes on average);
- setting B: it stops at 9.5 nodes on average and completes 25.5% of issues, vs 31.1% for Top-K and 29.1% for a
  score threshold at the same average size.

In setting A, cross-validation picked 0–5 epochs, so the learned decoder stays close to Top-K.

**Why it doesn't help.** The room exists: in both settings about 19% of test issues have their whole gold set in
the top 150 but are incomplete at K=20, and over half of those miss a single function. The picked set says little
about which candidate that is:
- about 55–58 candidates per issue ranked 21–150 share a file with a top-20 node, and only 2–3% of them are gold
  (vs 0.7–0.8% of the others);
- the other relations cover fewer of the missing gold nodes and are about as imprecise (2–4% gold);
- the encoder's message passing already sees these relations.

Results are in `results/decoder/` (per-issue CSVs and logs).

**What is still untried.**
- Decoder features from the encoder's hidden states (needs a hidden-state dump next to `--save-scores`).
- More training issues: the decoder sees only about 540 validation issues. Out-of-fold encoder scores on the
  training issues would give several times more.

Other open items from the proposal:
- GraphSAGE runs (the encoder is in `models.py`, use `--models sage`);
- held-out-repo evaluation (train on three repos, test on the fourth);
- recall-cost curves with budgets in code tokens (`attr` column of the node table).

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
