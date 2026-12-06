"""All result tables of the report, from results/runs/*.csv and results/bm25/*.csv.

Test set = the test issues of the three large repos (streamlink, dvc, pylint) pooled; csvkit trains but has only
13 test issues. Per-issue all@K is averaged over training seeds (a mean over runs, not a score ensemble).
Differences are paired by issue; [lo, hi] = 95% bootstrap CI over issues; * = CI excludes 0. Values in points (x100).

  Setting A  the task as defined: the complete gold set (incl. test functions written in the fix)
  Setting B  non-test gold only (nontest_labels.py); models trained on non-test labels
Selection: in each setting the single model with the best validation all@20 + all@50 (averaged over seeds) is the
final model. No ensembles.
usage: python evaluate.py
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import data

KS = (5, 10, 20, 50)
SHOW = (20, 50)

STEPS_A = [  # each row adds one change to the row above (GAT encoder throughout)
    ("1-hop anchor pool, MLP (no message passing)", "perrepo_onehop", "mlp"),
    ("+ GAT message passing", "perrepo_onehop", "gat"),
    ("+ BM25 score features", "perrepo_hybrid_feat", "gat"),
    ("+ BM25 top-100 added to the pool", "perrepo_hybrid", "gat"),
    ("+ PPR pool and distance labels", "perrepo_ppr", "gat"),
    ("+ past-issue layer", "perrepo_ppr_past", "gat"),
    ("+ past fixes also seed the PPR pool", "perrepo_pprcf_past", "gat"),
    ("+ joint training on all repos", "joint_pprcf_past", "gat"),
    ("+ evidence-walk layer", "joint_pprcf_past_walk", "gat"),
    ("+ test-to-source edges", "joint_pprcf_past_walk_tests", "gat"),
]
NOT_ADOPTED_A = [  # (change, run, model, compared-to run, model)
    ("BM25 pool expansion without BM25 features", "perrepo_hybrid_nodes", "gat", "perrepo_onehop", "gat"),
    ("Distance labels on the hybrid pool", "perrepo_dist", "gat", "perrepo_hybrid", "gat"),
    ("Distance labels + PPR scores as features", "perrepo_distppr", "gat", "perrepo_hybrid", "gat"),
    ("Hidden size 128 instead of 64", "joint_pprcf_past_h128", "gat", "joint_pprcf_past", "gat"),
    ("Listwise softmax loss added to BCE", "joint_pprcf_past_list", "gat", "joint_pprcf_past", "gat"),
    ("APPNP instead of GAT", "joint_pprcf_past_walk_tests", "appnp", "joint_pprcf_past_walk_tests", "gat"),
    ("R-GCN instead of GAT", "joint_pprcf_past_walk_tests", "rgcn", "joint_pprcf_past_walk_tests", "gat"),
    ("MLP instead of GAT", "joint_pprcf_past_walk_tests", "mlp", "joint_pprcf_past_walk_tests", "gat"),
    ("Query-conditioned GAT", "joint_pprcf_past_walk_qc", "qc-gat", "joint_pprcf_past_walk", "gat"),
    ("Query-conditioned GAT + FiLM", "joint_pprcf_past_walk_qc", "qcf-gat", "joint_pprcf_past_walk", "gat"),
]
STEPS_B = [
    ("1-hop anchor pool, GAT", "joint_onehop_nt", "gat"),
    ("+ hybrid pool (BM25 features + top-100)", "joint_hybrid_nt", "gat"),
    ("+ PPR pool, past-issue and walk layers", "joint_pprcf_past_walk_nt", "gat"),
    ("+ query-conditioned encoder with FiLM", "joint_pprcf_past_walk_qc_nt", "qcf-gat"),
]
NOT_ADOPTED_B = [
    ("Trained on all labels (incl. tests)", "joint_pprcf_past_walk", "gat", "joint_pprcf_past_walk_nt", "gat"),
    ("Query-conditioned GAT, no FiLM", "joint_pprcf_past_walk_qc_nt", "qc-gat", "joint_pprcf_past_walk_nt", "gat"),
    ("Test-to-source edges", "joint_pprcf_past_walk_tests_nt", "gat", "joint_pprcf_past_walk_nt", "gat"),
    ("MLP instead of GAT", "joint_pprcf_past_walk_nt", "mlp", "joint_pprcf_past_walk_nt", "gat"),
]
ENCODERS = [  # (encoder, setting A run, setting B run) on the final graphs
    ("MLP (no message passing)", ("joint_pprcf_past_walk_tests", "mlp"), ("joint_pprcf_past_walk_nt", "mlp")),
    ("APPNP", ("joint_pprcf_past_walk_tests", "appnp"), ("joint_pprcf_past_walk_tests_nt", "appnp")),
    ("GAT", ("joint_pprcf_past_walk_tests", "gat"), ("joint_pprcf_past_walk_tests_nt", "gat")),
    ("R-GCN", ("joint_pprcf_past_walk_tests", "rgcn"), ("joint_pprcf_past_walk_tests_nt", "rgcn")),
    ("Query-conditioned GAT", ("joint_pprcf_past_walk_qc", "qc-gat"), ("joint_pprcf_past_walk_qc_nt", "qc-gat")),
    ("Query-conditioned R-GCN", ("joint_pprcf_past_walk_qc", "qc-rgcn"), ("joint_pprcf_past_walk_qc_nt", "qc-rgcn")),
    ("Query-conditioned GAT + FiLM", ("joint_pprcf_past_walk_qc", "qcf-gat"), ("joint_pprcf_past_walk_qc_nt", "qcf-gat")),
]


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=None)
def run(tag, model):
    f = data.RESULTS / "runs" / f"{tag}__{model}.csv"
    return pd.read_csv(f) if f.exists() else None


def per_issue(tag, model, split="test", nontest=False, by_seed=False):
    """(repo, issue_id)-indexed all@K over the large repos, seed-averaged (or one frame per seed)."""
    if tag == "bm25":
        d = pd.concat([pd.read_csv(data.RESULTS / "bm25" / f"{r}.csv").assign(repo=r, seed=0) for r in data.BIG])
    else:
        d = run(tag, model)
        if d is None:
            return None
    col = "worst_rank_nontest" if nontest else "worst_rank"
    d = d[(d.split == split) & d.repo.isin(data.BIG)].dropna(subset=[col])
    for k in KS:
        d = d.assign(**{f"all@{k}": (d[col] <= k).astype(float)})
    cols = [f"all@{k}" for k in KS]
    if by_seed:
        return [g.set_index(["repo", "issue_id"])[cols] for _, g in d.groupby("seed")]
    return d.groupby(["repo", "issue_id"])[cols].mean().sort_index()


def diff(a, b, k, n=2000, seed=0):
    """Paired difference b - a on shared issues: (mean, lo, hi) in points."""
    i = a.index.intersection(b.index)
    d = (b.loc[i, f"all@{k}"] - a.loc[i, f"all@{k}"]).to_numpy() * 100
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.percentile(boot, [2.5, 97.5])


def fmt(m, lo, hi):
    return f"{m:+.1f}{'*' if lo > 0 or hi < 0 else ' '} [{lo:+.1f},{hi:+.1f}]"


# ---------------------------------------------------------------- tables
def step_table(title, steps, nontest):
    rows, prev = [], None
    bm = per_issue("bm25", None, nontest=nontest)
    rows.append({"configuration": "BM25 alone (reference)", "n": len(bm),
                 **{f"all@{k}": f"{100 * bm[f'all@{k}'].mean():.1f}" for k in SHOW}})
    for label, tag, model in steps:
        f = per_issue(tag, model, nontest=nontest)
        if f is None:
            print(f"  (missing run {tag}__{model})")
            continue
        row = {"configuration": label, "n": len(f)}
        for k in SHOW:
            row[f"all@{k}"] = f"{100 * f[f'all@{k}'].mean():.1f}"
            row[f"d@{k} vs row above"] = fmt(*diff(prev, f, k)) if prev is not None else ""
        rows.append(row)
        prev = f
    print(f"\n##### {title}\n" + pd.DataFrame(rows).fillna("").to_string(index=False))


def not_adopted(title, rows_in, nontest):
    rows = []
    for label, tag, model, ref_tag, ref_model in rows_in:
        f = per_issue(tag, model, nontest=nontest)
        r = per_issue(ref_tag, ref_model, nontest=nontest)
        if f is None or r is None:
            print(f"  (missing run {tag}__{model} or {ref_tag}__{ref_model})")
            continue
        rows.append({"change": label, "compared to": f"{ref_tag}:{ref_model}",
                     **{f"d@{k}": fmt(*diff(r, f, k)) for k in SHOW}})
    print(f"\n##### {title}\n" + pd.DataFrame(rows).to_string(index=False))


def val_score(tag, model, nontest):
    """Validation all@20 + all@50 over the large repos, computed per seed and averaged over seeds."""
    val = per_issue(tag, model, split="val", nontest=nontest, by_seed=True)
    return (np.mean([v["all@20"].mean() + v["all@50"].mean() for v in val]), len(val)) if val else (np.nan, 0)


def encoder_table():
    rows = []
    for label, a, b in ENCODERS:
        row = {"encoder": label}
        for name, (tag, model), nt in (("A", a, False), ("B", b, True)):
            f = per_issue(tag, model, nontest=nt)
            if f is None:
                continue
            row[f"{name} run"] = tag
            row[f"{name} val"] = round(val_score(tag, model, nt)[0], 3)
            row.update({f"{name} all@{k}": round(100 * f[f"all@{k}"].mean(), 1) for k in SHOW})
        rows.append(row)
    print("\n##### Encoders on the final graphs (val = all@20 + all@50 on validation)\n" +
          pd.DataFrame(rows).to_string(index=False))


def candidates(nontest):
    out = []
    for f in sorted((data.RESULTS / "runs").glob("*.csv")):
        tag, model = f.stem.split("__")
        if tag.endswith("_nt") == nontest:
            out.append((tag, model))
    return out


def select(title, nontest, refs):
    """Rank every run that has validation rows by val all@20 + all@50 (mean over seeds); report the top one."""
    rows = []
    for tag, model in candidates(nontest):
        val, seeds = val_score(tag, model, nontest)
        if not seeds:
            continue
        test = per_issue(tag, model, nontest=nontest)
        rows.append(dict(model=f"{tag}:{model}", seeds=seeds, val=round(val, 3),
                         **{f"test all@{k}": round(100 * test[f"all@{k}"].mean(), 1) for k in KS}))
    df = pd.DataFrame(rows).sort_values("val", ascending=False)
    print(f"\n##### {title}: candidates ranked on validation\n" + df.head(8).to_string(index=False))
    tag, model = df.iloc[0].model.split(":")
    best = per_issue(tag, model, nontest=nontest)
    print(f"-> chosen on validation: {tag}:{model}  (n={len(best)} test issues)")
    for name, (rt, rm) in refs.items():
        r = per_issue(rt, rm, nontest=nontest)
        print(f"   vs {name:22s} " + "  ".join(
            f"all@{k} {100 * best[f'all@{k}'].mean():.1f} vs {100 * r[f'all@{k}'].mean():.1f} {fmt(*diff(r, best, k))}"
            for k in SHOW))
    for repo in data.BIG:
        b = best.loc[repo]
        print(f"   {repo:10s} n={len(b):3d}  " + "  ".join(f"all@{k} {100 * b[f'all@{k}'].mean():.1f}" for k in KS))


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    step_table("Setting A (all gold): each row adds one change", STEPS_A, nontest=False)
    not_adopted("Setting A: measured and not adopted", NOT_ADOPTED_A, nontest=False)
    step_table("Setting B (non-test gold, trained on non-test labels): each row adds one change", STEPS_B, nontest=True)
    not_adopted("Setting B: measured and not adopted", NOT_ADOPTED_B, nontest=True)
    encoder_table()
    select("Setting A", False, {"1-hop GAT": ("perrepo_onehop", "gat"), "hybrid GAT": ("perrepo_hybrid", "gat"),
                                "BM25": ("bm25", None)})
    select("Setting B", True, {"1-hop GAT": ("joint_onehop_nt", "gat"), "hybrid GAT": ("joint_hybrid_nt", "gat"),
                               "BM25": ("bm25", None)})


if __name__ == "__main__":
    main()
