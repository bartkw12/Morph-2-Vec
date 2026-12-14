# scripts/layers/: layer sweep (Figure 1, "Best layer" paragraph). Owner: Tanya

**Status (2026-12-09): waiting for Tanya's PR**, promised for the week of 11 Dec. Until it arrives, `reproduce_paper.ipynb` shows "waiting for Tanya's sweep results" for Figure 1.

`compare_with_main_run.py` (here already) compares a sweep table with our main layer-8 run. It reports which sweep layer matches our layer 8 (`docs/layer8_reconciliation.md`, D1 in `docs/discrepancies.md`). It passes `--self-test`.

## What we need from Tanya

1. **The code** that produced Figure 1 and the layer-8/9 numbers in the text, as it was run. Add it to this folder (or `scripts/scoring/` for 3CosMul). Change hard-coded paths to command-line options that default to the repo's `outputs/...` layout.
2. **The exact commands**, in order, with the split, the layers, the probe used per layer (one retrained probe per layer?), the trial seed, and the hardware and runtime.
3. **Layer indexing.** Is "layer 8" `hidden_states[8]` of Hugging Face `Wav2Vec2Model(output_hidden_states=True)` (the output of Transformer block 8, as in our pipeline and in Gauthier et al.), or `hidden_states[7]` / block 9? The text and Table 1 differ by exactly one layer.
4. **Trial set.** Which conditions and filters were used: the authors' experiment list? Figure 2's subsets ("auto-class regular only", "no modals, be, homographs": 886 / 716 trials)? Seed 42?
5. **The output table**, `results/layers/layer_sweep.csv`, in long format, one row per layer × space × condition:

| Column | Meaning |
|---|---|
| `layer` | 1-12, as in the paper's Figure 1 |
| `space` | `Word` (probe) or `Wav2Vec` (raw) |
| `condition` | `regular`, `irregular`, `random` (or the experiment name; anything containing "irreg" counts as irregular) |
| `mean_rank` | mean rank of the correct word (0 = nearest) |
| `top1` | top-1 accuracy (if computed) |
| `n_trials` | trials in the cell |
| `ci_low`, `ci_high` | 95% CI of the mean rank (as in Figure 1's bands) |

Then:

    python scripts/layers/compare_with_main_run.py results/layers/layer_sweep.csv

writes `outputs/final/tables/layer_comparison.csv` and says whether the sweep's layer 8 or a neighbouring layer matches our main run.
