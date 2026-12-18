# scripts/scoring/: 3CosAdd vs 3CosMul at layer 8 (Table 1). Owner: Tanya

**Status (2026-12-17): in the repository** (Tanya's PR #3). `reproduce_paper.ipynb` recomputes Table 1's 3CosMul column from her per-trial results and checks all 20 numbers of Table 1 (`paper/numbers.csv`).

## The code

3CosMul is an option of the analogy code itself, off by default:
- `src/analysis/analogy.py`: `analogy_distances(..., method="3cosmul")`, Levy & Goldberg (2014): cos(x, a\*) · cos(x, b) / (cos(x, a) + ε), each cosine mapped to [0, 1] by (cos + 1)/2, ε = 10⁻³ (paper Eq. 2). The candidates, the exclusion of *c*'s tokens and the token-level ranks are the same as for 3CosAdd.
- `notebooks/analogy/run.ipynb`: the `analogy_method` parameter.
- `scripts/run_pipeline.py --analogy-method 3cosmul`: writes to `outputs/analogy/runs_3cosmul/` and `runs_id_3cosmul/`, next to the 3CosAdd runs.
- `scripts/mac/run_layers_3cosmul.py`: the same runs on a Mac (Apple MPS), one layer at a time.

With the defaults (`3cosadd`, `fast=False`), the scoring is the same computation as before, so the paper's other results are unchanged.

## How Table 1 was made

1. 3CosAdd: the layer sweep's runs (`scripts/layers/README.md`).
2. 3CosMul on the same trials (the trial sampling depends only on the seed and the analogy inputs, not on the scoring rule), layers 6–8, reusing the sweep's probes:

       python scripts/run_pipeline.py --split train-clean-100 --layers 6-8 --stage analogy --analogy-method 3cosmul

   Tanya ran this on a Mac with `scripts/mac/run_layers_3cosmul.py` (raw model; `--probe` for the Word space).
3. `notebooks/layers/layers678_3cosadd_vs_3cosmul.ipynb` pairs the trials of the two rules (it stops if any trial's words differ) and writes `outputs/feasibility/layers678_3cosadd_vs_3cosmul/tables/` and `figures/`.

Table 1 is `tables/conditions.csv` at layer 8, with the rows "past regular (auto-class regular only)", "past irregular (no modals, be, homographs)", "plural NNS regular", "3sg VBZ regular" and "random pair".

## Committed per-trial results

`outputs/feasibility/layers678_3cosadd_vs_3cosmul/raw_results/{word,wav2vec}/w2v2_{6,7,8}/experiment_results.csv.gz` are the 3CosMul runs, copied there by hand. Route A recomputes the 3CosMul rows of `conditions.csv` from them with `compare_layers.py` and checks them against the committed table (`scripts/paper/reproduce.py`, `scoring_mul`). The 3CosAdd per-trial files belong to the sweep and are not committed.
