# scripts/scoring/: 3CosAdd vs 3CosMul at layer 8 (Table 1). Owner: Tanya

**Status (2026-12-09): waiting for Tanya's PR**, promised for the week of 11 Dec. Until it arrives, `reproduce_paper.ipynb` shows "waiting for Tanya's scoring results" for Table 1.

## What we need from Tanya

1. **The code** that scores the analogy trials with 3CosMul (paper Eq. 2: cos' = (cos + 1)/2, ε = 10⁻³). Change hard-coded paths to command-line options that default to the repo's `outputs/...` layout.
2. **The exact commands**, with the split, the layer and the probe, and the hardware and runtime.
3. **Which trials.** Table 1 says "same trials" for Add and Mul. Are they the main run's trials (`outputs/analogy/runs*/`, as in Figure 2) or the layer sweep's? Our main run's 3CosAdd layer-8 mean ranks differ from Table 1's Add column. Word: 5.1 / 1,480 vs 4.4 / 1,338; Wav2Vec: 7.1 / 1,477 vs 4.8 / 1,721 (`docs/layer8_reconciliation.md`).
4. **Exclusions.** Are tokens of *c* excluded as in the main pipeline, and are tokens of *a* and *b* candidates? Are ranks over tokens or word types?
5. **The output table**, `results/scoring/add_vs_mul_layer8.csv`, one row per space × condition × method:

| Column | Meaning |
|---|---|
| `space` | `Word` or `Wav2Vec` |
| `condition` | `regular`, `irregular`, `plural`, `3sg`, `random` (Table 1's rows) |
| `method` | `add` or `mul` |
| `mean_rank` | mean rank of the correct word (0 = nearest) |
| `top1` | top-1 accuracy (if computed) |
| `n_trials` | trials in the cell |
| `ci_low`, `ci_high` | 95% CI of the mean rank, if computed |
