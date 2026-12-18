# Tested, unreported results

Experiments that were planned in the project proposal and run, but are **not reported in the paper**. They are kept in the repository so they can be rerun or picked up later. Nothing in the paper's figures or tables depends on this folder.

## `standardization/`: z-scoring the vectors before scoring (layers 6–8)

**Question:** if every dimension of the word-token vectors is z-scored over all 334,008 word tokens before the cosines are computed (against "rogue" high-variance dimensions; Timkey & Van Schijndel, 2021), do the past-tense results change, and does 3CosMul still lose to 3CosAdd on the word probe?

The paper only notes that standardization is unnecessary in the probe space; these runs are not in it.

- `layers678_3cosadd_standardized_quick.ipynb`: 3CosAdd as is vs. 3CosAdd on standardized vectors, raw wav2vec2 and the word probe, layers 6–8. Has been run; its figures and table are in `outputs/`.
- `layers678_standardized.ipynb`: the full comparison (3CosAdd and 3CosMul, each with and without standardizing, with bootstrap CIs). Not run yet; it writes to `outputs/` when run.

Both read the analogy results from `outputs/analogy/runs{,_id}_<method>[_std]/`, produced on a Mac with:

```bash
caffeinate -i python scripts/mac/run_layers_3cosmul.py --pooled --method 3cosadd --standardize --fast --layers 6-8
caffeinate -i python scripts/mac/run_layers_3cosmul.py --probe --method 3cosmul --standardize --fast --layers 6-8
```

The code behind these runs lives with the rest of the pipeline, off by default so the paper's results are unchanged:

- `notebooks/analogy/run.ipynb`: `standardize_vectors` and `fast_scoring` parameters (both `False` by default).
- `src/analysis/analogy.py`: `analogy_distances_fast` and the `fast` option of `run_experiment_equiv_level` (same results up to floating-point rounding).
- `scripts/mac/run_layers_3cosmul.py`: `--method`, `--standardize` and `--fast`.

Run the notebooks in the `m2v-layers` environment; they find the repository root on their own.
