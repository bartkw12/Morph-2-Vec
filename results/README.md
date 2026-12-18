# results/: small committed inputs

These are the inputs that cannot be regenerated cheaply, or that were made by hand. The result tables behind the paper are committed where the scripts write them, not copied here, so a table has exactly one copy (see the map below).

## Contents

| Path | What | Source |
|---|---|---|
| `probes/seed42/` | The paper's word probe: best checkpoint 3,200 (24,608 parameters: a 768 → 32 linear map plus bias). `config.json`, `pytorch_model.bin` and `trainer_state.json` (training log, eval loss and mAP per 200 steps). | `outputs/models/librispeech-train-clean-100/w2v2_8/ffff_32/word_broad_10frames_fixedlen25/checkpoint-3200` |
| `probes/seed1/`, `probes/seed2/` | The two retrained probes for the seed check (best checkpoints 3,600 and 4,400). | `outputs/final/seeds/seed{1,2}/model/` (`scripts/past_tense/09_seed_probes.py`) |
| `false_friends/ff_items.csv` | The reviewed list of regular-ending false-friend pairs (121 pairs, 46 kept, with a reason for every drop). `scripts/false_friends/regular_endings/02_items_and_summary.py` regenerates it from the rules and fails if the result differs from this file. | Cloud session of 3 Dec, reviewed |

`false_friends/ablaut/` is the exception to "made by hand or expensive": it is the output of Nigel's notebook, kept here because his Figure 4 analysis has no `outputs/` folder of its own.

Load a probe with `src.models.integrator.ContrastiveEmbeddingModel.from_pretrained("results/probes/seed42")`. The files are byte-identical copies of the checkpoints (the `best_model_checkpoint` field in `trainer_state.json` still names the original training folder).

## Where the paper's result tables are (committed in place)

| Paper item | File |
|---|---|
| Figure 2 (same-class top-1) | `outputs/feasibility/tables/table9_regular_vs_irregular.csv`, `table4_reproduction_agreement.csv` |
| Figure 3 (regular step to each class, no-step baseline) | `outputs/past_tense/tables/t1_transfer_summary.csv`, `t7_zero_offset.csv` |
| Table 2 (where the regular step lands) | `outputs/past_tense/tables/t3_nearest_neighbours.csv` |
| In-text 66% / 6% (errors ending in [t]/[d], base + [t]/[d]) | `outputs/past_tense/tables/t4_overreg_proxy.csv`; availability: `outputs/final/tables/t8_vocab_availability*.csv` |
| Two-bin grouping (12%, 14%) | `outputs/past_tense/tables/t2_two_bin.csv` |
| Verb classes and the 64 excluded pairs (`exclude_reason`) | `outputs/past_tense/tables/vbd_classes.csv`, `class_counts.csv` (made by `scripts/past_tense/01_make_classes.py`) |
| Reproduction of Gauthier et al. (8/8 and 41/50 cells, ratios 0.94 / 0.89) | `outputs/feasibility/tables/table2_fig3_reproduction.csv`, `table3_fig4_allomorphs.csv`, `table4_reproduction_agreement.csv` |
| Seed check, last-third pooling | `outputs/final/tables/t9_seed_variability.csv`, `t10_final_frames_pooling.csv` |
| Regular-ending false friends | `outputs/false_friends/regular_endings/ff_*.csv` |
| Figure 1 (layer sweep) | `outputs/feasibility/layers/tables/layers_conditions.csv`, `layers_best.csv` (`scripts/layers/README.md`) |
| Table 1 (3CosAdd vs 3CosMul, layer 8) | `outputs/feasibility/layers678_3cosadd_vs_3cosmul/tables/conditions.csv`; the 3CosMul per-trial results in `raw_results/` (`scripts/scoring/README.md`) |
| Figure 4 (vowel-change false friends, test-clean) | `results/false_friends/ablaut/ff_ablaut_ranks.csv` (+ `.json`: which probe embeddings ranked it), written by `notebooks/geometry/ablaut_analogy.ipynb`. Pairs and trial counts match the paper; the ranks come from Bart's test-clean probe until Nigel's probe is committed (`scripts/false_friends/ablaut/README.md`) |
