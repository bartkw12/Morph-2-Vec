# scripts/layers/: layer sweep (Figure 1, "Best layer" paragraph). Owner: Tanya

**Status (2026-12-17): in the repository** (Tanya's PR #3). `reproduce_paper.ipynb` redraws Figure 1 from her table and checks the paper's numbers against it (`paper/numbers.csv`, section "Best layer").

## What it does

`compare_layers.py` runs the past-tense analysis of the feasibility notebook (Part 4) on every wav2vec2-base layer, with the notebook's own code:
- the [t] / [d] / [ɪd] grid (feasibility Figure 6);
- regular vs. irregular past against plural -s, 3sg -s and the random-pair control (feasibility Figure 7, the paper's Figure 2 conditions).

`notebooks/layers/past_tense_layers.ipynb` runs the same steps one by one, with a description of each: the data checks, our layer 8 against the feasibility run, the main figure, the best layer, the ending grid and the verbs that fail. It needs only pandas, numpy, matplotlib and seaborn, and takes about a minute on a CPU.

## How it was run

1. The analogy runs for every layer, on a GPU cluster, with one Word probe trained per layer on train-clean-100:

       python scripts/run_pipeline.py --split train-clean-100 --layers 0-11

   This writes `outputs/analogy/runs/…/w2v2_<L>/…/experiment_results.csv` (Word) and `outputs/analogy/runs_id/…/w2v2_<L>/experiment_results.csv` (Wav2Vec). Each layer needs about 115 GB of disk while it runs.
2. The analysis (CPU):

       python scripts/layers/compare_layers.py      # or run notebooks/layers/past_tense_layers.ipynb

## Outputs (committed, `outputs/feasibility/layers/`)

| File | Contents |
|---|---|
| `tables/layers_conditions.csv` | mean rank, top-1, median rank, with 95% item-bootstrap CIs, per layer, space and condition (Figure 1) |
| `tables/layers_best.csv` | the best layer per space and condition, by top-1 and by mean rank |
| `tables/layers_allomorph_grid.csv` | the [t] / [d] / [ɪd] / irregular grid per layer |
| `tables/layers_per_verb.csv.gz` | per-verb mean ranks |
| `tables/layer8_vs_feasibility.csv` | the sweep's layer 8 next to the Figure 2 run's layer 8 |
| `figures/` | the plots; `fig_layers_conditions.*` is Figure 1 |

The sweep's per-trial files (12 layers × 2 spaces) are not committed, so route A reads these tables as committed.

## Layer numbering and the draft (D1)

Layer *L* is `hidden_states[L]` of the Hugging Face model (0 = the input to the Transformer, 8 = the output of block 8), as everywhere in this repository. In this numbering the regular past is best at **layer 7** in both spaces (Word 1.9, Wav2Vec 4.2), the irregular past at **layer 8** for Word (1,338) and **layer 7** for Wav2Vec (1,267). The draft's "Best layer" paragraph quotes exactly these values but calls the layers 8, 8, 9 and 8, i.e. one too high; Table 1's layer 8 is the sweep's layer 8 ([`docs/discrepancies.md`](../../docs/discrepancies.md), D1).

The sweep drew its own trials (same conditions and trial counts as Figure 2) and trained its own probes, so its layer 8 differs a little from the Figure 2 run's: in Figure 2's conditions top-1 is within 1.5 points, mean ranks differ more (they are dominated by a few very bad trials), and the small [t]/[d]/[ɪd] grid cells differ by up to 9 points. See `tables/layer8_vs_feasibility.csv`.

`compare_with_main_run.py` was written before the sweep arrived, for a table numbered 1–12; `layer8_vs_feasibility.csv` now answers its question.
