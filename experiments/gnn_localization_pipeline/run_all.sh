#!/usr/bin/env bash
# Full pipeline: data -> candidate pools and graph layers -> training -> report tables.
# A GPU is strongly recommended for training. Data paths: see data.py (GREPO_RAW, GREPO_PREPARED, GREPO_RESULTS).
set -euo pipefail

# 1. data (about 40 GB with embeddings) and the 1-hop anchor pools
python data.py --download --embeddings
python data.py --onehop                                      # onehop

# 2. candidate pools
python bm25.py                                               # BM25 top-1000 per issue + baseline results
python hybrid_pool.py                                        # hybrid: 1-hop + BM25 top-100, BM25 features
python hybrid_pool.py --n 0 --variant hybrid_feat            # ablation: BM25 features only
python hybrid_pool.py --no-features --variant hybrid_nodes   # ablation: BM25 nodes only
python ppr_pool.py                                           # dist, distppr (ablations), ppr
python ppr_pool.py --cf                                      # pprcf: PPR also seeded by past fixes

# 3. heterogeneous layers
python past_issues.py --build ppr pprcf                      # ppr_past, pprcf_past
python evidence_walk.py --base pprcf_past                    # pprcf_past_walk
python test_links.py --base pprcf_past_walk                  # pprcf_past_walk_tests
python query_embeddings.py --base pprcf_past_walk            # pprcf_past_walk_qc + qc_table.pt
python nontest_labels.py --variants onehop hybrid pprcf_past_walk pprcf_past_walk_tests pprcf_past_walk_qc

# 4. setting A: all gold
python train.py --per-repo --variant onehop --models mlp gat
for v in hybrid_feat hybrid_nodes hybrid dist distppr ppr ppr_past; do
  python train.py --per-repo --variant $v --models gat
done
python train.py --per-repo --variant pprcf_past --models gat appnp mlp
python train.py --variant pprcf_past --models gat appnp mlp
python train.py --variant pprcf_past --models gat appnp --hidden 128
python train.py --variant pprcf_past --models gat appnp --loss bce+list
python train.py --variant pprcf_past_walk --models gat appnp mlp
python train.py --variant pprcf_past_walk_tests --models gat appnp mlp rgcn --save-scores
python train.py --variant pprcf_past_walk_qc --models qc-gat qcf-gat qc-rgcn qc-appnp qc-mlp

# 5. setting B: non-test gold
python train.py --variant onehop_nt --models gat
python train.py --variant hybrid_nt --models gat
python train.py --variant pprcf_past_walk_nt --models gat appnp mlp
python train.py --variant pprcf_past_walk_tests_nt --models gat appnp rgcn
python train.py --variant pprcf_past_walk_qc_nt --models qc-gat qcf-gat qc-rgcn qc-appnp qc-mlp --save-scores

# 6. tables
python evaluate.py | tee results/summary.txt

# 7. set decoder on the final encoder of each setting (uses the scores saved above)
mkdir -p results/decoder
python decoder.py --scores joint_pprcf_past_walk_tests__rgcn --variant pprcf_past_walk_tests \
                  --emb-variant pprcf_past_walk_qc --name A | tee results/decoder/A.log
python decoder.py --scores joint_pprcf_past_walk_qc_nt__qcf-gat --variant pprcf_past_walk_qc_nt \
                  --name B | tee results/decoder/B.log
